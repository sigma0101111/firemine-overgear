"""Engine-selection matrix: which engine can run a model on this machine, and which one to use.

For every engine the matrix evaluates hard gates (architecture, geometry, expert quantization,
memory), soft warnings, a suggested launch configuration and a cost-model
estimate. Measured benchmark results for the same model, engine and machine take precedence over
estimates when more than one engine is eligible. Every constant is in COST_CONSTANTS (documented
in docs/multi-engine.md) and can be overridden from the "cost" section of the config. Estimates
are labelled as such; nothing here is a measurement.
"""
from __future__ import annotations

import bisect
import functools
import itertools
import math
import os
from dataclasses import dataclass, field, replace

from . import benchdb as benchdb_module, dflash2, gguf, llama_arch
from .calibrate import SUITE as CALIBRATION_SUITE
from .engines import llama as llama_engine, strata_q4 as q4engine
from .engines.inkling import ARCHES as INKLING_ARCHES
from .engines.llama import FLAVOURS as LLAMA_FLAVOURS, WRITTEN as LLAMA_WRITTEN
from .hardware import hardware_key, select_gpu

GIB = 1 << 30
MIB = 1 << 20
MTP_VOCAB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mtp_vocab")

# name -> (value, unit, basis). Values marked "assumed" are placeholders until measured locally.
COST_CONSTANTS = {
    "vram_bandwidth_gbs": (960.0, "GB/s", "nominal RX 7900 XTX GDDR6 bandwidth, 384 bits at 20 Gbps "
                                          "(docs/amd-rdna3.md)"),
    "strata_decode_efficiency": (0.5, "fraction of VRAM bandwidth", "assumed; not fitted to a measurement"),
    "host_expert_bandwidth_gbs": (20.0, "GB/s",
                                  "assumed, conservative: experts served from host RAM by Strata's CPU kernels"),
    "ssd_bandwidth_gbs": (0.4, "GB/s", "measured: sequential reads of a model shard from the SATA SSD, 0.31 to "
                                       "0.53 GB/s (docs/amd-rdna3.md); experts read beyond the RAM budget"),
    "gpu_compute_tflops": (61.4, "TFLOPS", "nominal FP32 vector rate of the 96-CU RX 7900 XTX at 2.5 GHz "
                                           "(96 CU x 64 lanes x 2 issued x 2 FLOP x 2.5 GHz); order of magnitude only"),
    "strata_prefill_efficiency": (0.2, "fraction of compute", "assumed; not fitted to a measurement"),
    "estimate_context_tokens": (4096, "tokens", "context at which decode KV reads are estimated"),
    "min_context_tokens": (4096, "tokens", "smallest context the memory gates require"),
    "context_cap_tokens": (65536, "tokens", "upper bound of a suggested --max-context; for Strata also past the "
                                           "model's trained context (YaRN) while every expert stays in VRAM or RAM"),
    "vram_runtime_reserve_mib": (512, "MiB", "assumed driver/runtime VRAM outside the engine's accounting"),
    "display_reserve_mib": (3072, "MiB", "VRAM left to the desktop when a display is connected to the GPU and the card's memory in use cannot be read: the floor "
                                         "for a card with no reading. With a reading the matrix reserves what the other clients of the card hold now plus "
                                         "display_margin_mib, whatever a connector says (the desktop held 0.4 to 0.8 GiB with a display connected and "
                                         "without one, 2026-12-08 to 12-14; 3072 put five expert blocks of Qwen4-35B-A3B on the CPU and halved prompt reading)"),
    "display_margin_mib": (384, "MiB", "VRAM the matrix leaves beyond what the other clients of the card hold when it reads them: the desktop's growth after the "
                                       "reading. The compositor's use ranged over 421 to 787 MiB in one afternoon (2026-12-08, 366 MiB) and 728 to 817 MiB over one "
                                       "night (2026-12-13/14, the arms of overgear's series scout-s2, `vram_before`), rounded up to 384; the Strata engines keep their own "
                                       "--vram-reserve flag for it instead (they size their expert cache from the VRAM that is free when they start)"),
    "strata_workspace_mib": (1536, "MiB", "assumed Strata dense-path scratch"),
    "strata_engine_reserve_mib": (700, "MiB", "Strata's default --vram-reserve-mib (upstream's serve/runconfig.py)"),
    "strata_kv_vram_share": (0.25, "fraction", "assumed share of free VRAM a suggested Strata context may use; "
                                               "the rest caches experts"),
    "strata_kv_resident_cells": (0, "cells", "K/V cells per attention layer Strata keeps in VRAM, the rest pinned in "
                                             "RAM (--kv-resident; 0 keeps the whole K/V in VRAM): at 1048576 tokens "
                                             "32768 kept 96% of the decode speed, the whole K/V in VRAM 78% "
                                             "(docs/amd-rdna3.md)"),
    "llama_workspace_mib": (2048, "MiB", "assumed: the part of llama.cpp's compute buffers that does not grow with the context, at llama-server's -ub 512, for a GGUF with no measured terms of its own. "
                                         "The mask of the K/V, which does grow, is counted apart (`llama_swa_mask_row_bytes`), and so is a micro-batch past 512 (`llama_ubatch_row_hidden_bytes`). It was "
                                         "143.8 MiB for Huihui-Qwen3.5-4B-abliterated Q8_0 at 262144 tokens and for the same model with an MTP head, no drafts asked for, at 131072 (8 KiB apart), 145.8 "
                                         "for MiniCPM5-15B-A2.5B i1-IQ3_S at 131072, and 209 with the MTP head's own context: what the card held when ready less the weights, the K/V and the mask "
                                         "(llama.cpp 1579b025, Vulkan, overgear's arms of 2026-12-08 to 12-17). The default and the 768 of this machine's configuration are over it. For a GGUF whose "
                                         "header sizes no context token (nemotron_h, granitehybrid, lfm2) it also stands for the K/V, its mask and the recurrent state, which nothing else counts"),
    "llama_ubatch_row_hidden_bytes": (64, "bytes", "per row of the micro-batch (-ub) past llama-server's 512 and per value of the hidden size, in each llama.cpp context: what the compute buffers take "
                                                   "beside that row's mask of the K/V (`llama_swa_mask_row_bytes` for every context token), for a GGUF with no terms of its own (no sliding window, "
                                                   "indexer, kv source layers or K/V heads of each block), whose buffers at 512 are `llama_workspace_mib`'s assumption. A MoE model takes 4 x (2 x the "
                                                   "experts a token uses + 2) bytes instead when that is more. From the card's VRAM when ready less before the start, on ladders that change -ub alone "
                                                   "(overgear's screens, llama.cpp 1579b025, Vulkan, `-fa on -ctk q4_0 -ctv q4_0`): each step over its rows, less 2 bytes a context token, for each value "
                                                   "of the hidden size. Huihui-Qwen3.5-4B-abliterated Q8_0 (qwen35, 2560 wide, 262144 tokens, 2026-12-17 to 12-21): 63.2 on every step from 128 to 2048 "
                                                   "(7,043,100,672 bytes at -ub 128, 7,130,923,008 at 256, 7,306,575,872 at 512, 7,657,869,312 at 1024 and 8,360,464,384 at 2048), taken as 64. "
                                                   "MiniCPM5-15B-A2.5B i1-IQ3_S (2048 wide, 16 experts used, 131072 tokens, 2026-12-09): 132.0 on every step from 128 to 1024, 4 x (2 x 16 + 1). "
                                                   "gemma-4-26B-A4B UD-IQ3_S (2816 wide, 8 used, 131072 tokens, 2026-12-09): 72.0, 4 x (2 x 8 + 2), less the cells and the mask of its window layers, "
                                                   "which grow with -ub too (94.3 with them). So the peak of a MoE graph is two F32 outputs for each expert used ([n_embd, n_expert_used, n_tokens], "
                                                   "build_moe_ffn of src/llama-graph.cpp) and one or two hidden states more, and it does not add to a dense layer's. Nemotron-3-Nano-4B Q8_0 (a hybrid "
                                                   "that the matrix sizes no context for, 3136 wide) took 73.0, and the MTP head's context 36.8 (the arm `dub128` of Qwen3.5-4B with a head, 131072 "
                                                   "tokens: 356,384 bytes a row with its mask), charged the same 64. HIP past 512 was not measured and is taken to cost the same. Nothing is given back "
                                                   "under 512, where the workspace stands as it is"),
    "llama_ram_left_gib": (8, "GiB", "assumed RAM kept for the system when llama.cpp holds weights in host memory"),
    "llama_ctx_checkpoints": (32, "checkpoints", "context checkpoints llama-server keeps per slot for a model whose recurrent state cannot be rolled back: "
                                                 "n_ctx_checkpoints, --ctx-checkpoints, 32 by default (common/common.h:682 of b13448), none passed "
                                                 "by the launcher, which runs one slot (-np 1). Each is a copy of the slot's recurrent state in host "
                                                 "memory (create_checkpoint, tools/server/server-context.cpp:2951: llama_state_seq_get_data_ext with "
                                                 "LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY into a std::vector; llama-kv-cache.cpp:2394 writes no K/V for "
                                                 "full attention, llama_memory_recurrent::state_write_data one row of r and of s a layer): "
                                                 "a recurrent model's `recurrent` bytes, once each. Drafting adds the slot's speculative checkpoint, "
                                                 "the same size (spec_ckpt, server-context.cpp:4217, for a model whose memory cannot remove part of "
                                                 "a sequence). The cap, from the source read of b13448, not measured on this machine: a session "
                                                 "reaches it by one checkpoint for each checkpoint_min_step = 8192 tokens of its prompt and its "
                                                 "user messages. Counted for the architectures whose recurrent state the matrix sizes "
                                                 "(LLAMA_DELTA_PRODUCT_ARCHES)"),
    "llama_nemochonk_hip_target_row_bytes": (6, "bytes", "per cached token and per micro-batch row (-ub) of the target's context on llama-next-hip, for a GGUF with the K/V "
                                                       "heads of each block (nemochonk): the indexer's F32 scores (4 bytes) and the F16 mask that the top-k builds from them "
                                                       "(2; src/models/nemochonk.cpp:346-351 and build_top_k_mask of b13448). Measured on Mistral 5 Nano at 1048576 tokens, "
                                                       "--n-cpu-moe 38, MTP 1, --spec-draft-n-ubatch 32, the card's VRAM after a 9,267-token prompt (2026-12-18, "
                                                       "exploration): -ub 512 with a 9,200 MiB cache 23,718 MiB, -ub 1024 with a 6,200 MiB cache 23,909 MiB, which takes "
                                                       "3,191 MiB for the 512 rows added, 6.2 bytes a row; and `-ub 2048` asks one buffer of 12.5 GiB at that context "
                                                       "(6.1 bytes a row), which cannot be allocated"),
    "llama_nemochonk_hip_draft_row_bytes": (4, "bytes", "the same for the MTP draft's context (--spec-draft-n-ubatch): 480 rows less (512 to 32) freed 1,962 MiB at "
                                                        "1048576 tokens, 4.1 bytes a row, between the starts with 8,000 MiB of cache (-ub 512, the draft's micro-batch at its "
                                                        "default, 24,480 MiB) and 9,200 MiB (23,718 MiB), 2026-12-18, exploration. The draft's context does not take the target's "
                                                        "2 bytes more"),
    "llama_nemochonk_vulkan_compute_bytes_per_token": (1382, "bytes", "per context token and per llama.cpp context, what llama-next-vulkan's compute buffers grow by for a GGUF "
                                                                      "with the K/V heads of each block (nemochonk), in place of rows of scores: the Vulkan start did not grow with "
                                                                      "-ub or with the draft's micro-batch where the HIP one did. Mistral 5 Nano at 1048576 tokens, MTP 1, the VRAM "
                                                                      "after three short prompts less the weights on the card and the K/V (2026-12-18, exploration): 3,363 MiB at "
                                                                      "--n-cpu-moe 31, -ub 512 and the draft's 512, and 3,300 MiB with the cache (--n-cpu-moe 38, 7,000 MiB, -ub 1024, "
                                                                      "the draft's 32): the same within 63 MiB, so no rows; the 3,330 MiB between them, less the 566 MiB of the runtime "
                                                                      "reserve and the recurrent state, is two contexts of 1,382 bytes. Two starts. The matrix had planned 4,696 MiB of "
                                                                      "compute buffers and 1,280 of reserves for the first, 2.7 GiB more than the engine took"),
    "llama_nemochonk_workspace_mib": (0, "MiB", "the compute buffers' fixed part of a GGUF with the K/V heads of each block (nemochonk), in place of `llama_workspace_mib`'s assumed "
                                                "2048: the three starts on llama-next-hip (-ub 512 with the draft's 512 and 32, -ub 1024 with 32) are matched to 87 MiB by the "
                                                "per-token terms, the 512 MiB of the runtime reserve, HIP's 965 and the recurrent state, with none"),
    "llama_draft_ubatch": (32, "tokens", "the micro-batch of the MTP draft context that the matrix plans for a GGUF with the K/V heads of each block (nemochonk), passed as "
                                         "--spec-draft-n-ubatch when it is not the target's -ub: llama-server's default is the target's, and the draft's rows of scores and mask "
                                         "(`llama_nemochonk_hip_draft_row_bytes` a row and cached token) take 1,962 MiB more of the card at 1048576 tokens at 512 than at 32. "
                                         "On llama-next-hip with the pinned load mode and 0.9 of the misses on the CPU (2026-12-18, three prompts of 15 to 700 tokens, a 9,267-token "
                                         "prompt): 8,000 MiB of cache with the default draft micro-batch 50.8 tok/s and prompt 403 tok/s, 9,200 MiB with 32 51.1 and 407: nothing "
                                         "measurable, and a 1,200 MiB larger cache. The start option draft_ubatch plans and passes another"),
    "llama_cache_margin_mib": (1024, "MiB", "VRAM the expert cache's plan leaves free beyond every term it counts: llama.cpp's own margin for its fitting, "
                                            "--fit-target, 1024 MiB (common/common.h:519 of b13448). The exploration without it ran llama-next-hip at 25.7 GB of the card's "
                                            "25.75 GB (--moe-cache-mib 8000, three prompts): too close, and HIP does not spill into system memory (a start that overflows "
                                            "stops). Held beside the other llama_* reserves: with the nemochonk terms fitted to the starts of 2026-12-18 the plan is 66 to 185 MiB over what they "
                                            "took, and they held a 9,267-token prompt with 815 MiB free (9,200 MiB of cache, -ub 512) and 624 free (-ub 1024, 6,200), "
                                            "243 free after a 597,554-token prompt; 10,200 MiB died on the 9k one"),
    "llama_cache_desktop_mib": (1216, "MiB", "VRAM the expert cache's plan leaves to the other clients of the card at the least, whatever they hold when the card is read: the larger of this and "
                                             "`display_margin_mib` over what they hold now is reserved for the cache, so that the cache is the same one while the compositor's use moves "
                                             "(421 to 787 MiB in one afternoon, 728 to 817 over one night, 2026-12-08 to 12-14: 817 and the 384 of margin, to a step of 64), and two arms of a "
                                             "series, or an arm and the adoption that follows it, start with one cache. A card that holds more than 832 MiB for others is a real change and "
                                             "the cache gives up the difference. Costs an idle card (27 MiB held) 805 MiB of cache: Mistral 5 Nano on llama-next-hip ran 50.8 tok/s with 8,000 and "
                                             "51.1 with 9,200 MiB (2026-12-18, the draft's micro-batch 512 and 32)"),
    "llama_cache_ram_left_gib": (5, "GiB", "RAM the pinned load mode (-lm none), with the expert cache or without, must leave free: its host weights are anonymous pinned memory, which the "
                                           "kernel cannot evict, so what is left is what the desktop and the page cache have. The user decided on 2026-12-18 that Nano may leave "
                                           "about 6 GiB free; the exploration's -lm none start held 48.3 GiB of anonymous memory and 5.8 to 6.1 GiB stayed available, and "
                                           "5 GiB is below that. The user's to set (config cost); under it the plan is the mapped mode (-lm mmap)"),
    "llama_cache_engine_ram_gib": (1.1, "GiB", "what the -lm none start holds as anonymous memory beyond the host experts, the host-only tables and the context "
                                               "checkpoints: the exploration's 48.3 GiB, less 44.62 (28 trunk blocks of experts) + 0.80 (token_embd.weight) + 1.75 "
                                               "(33 checkpoints) = 1.13 GiB (the server's own buffers, the cache's host state: slot maps, LRU lists). One start; "
                                               "not measured at another context"),
    "llama_prompt_cache_mib": (8192, "MiB", "the host RAM that llama-server's prompt cache may hold, which the launcher caps with the engine's own `--cache-ram` (-cram) when RAM "
                                            "does not allow it: the default of both builds (cache_ram_mib = 8192, common/common.h:685 of b13448). Every new task saves the idle slot's "
                                            "whole state, its context checkpoints included, into it, and the oldest entry goes only when it is full (tools/server/server-context.cpp, "
                                            "server-slot-sched.cpp:664-725). One Mistral 5 Nano start (llama-next-vulkan, `refusals-run` of 2026-12-18, 213 requests): the first "
                                            "'making room' after 72 requests, then 105 evictions of 164-175 MiB entries, the cache at its 8 GiB for the last 100 minutes; the pinned "
                                            "plan leaves about 6 GiB, which 36 entries pass. The row counts it as anonymous RAM beside the checkpoints, and with the pinned load "
                                            "mode caps it at `llama_pinned_prompt_cache_mib`, or at what leaves `llama_cache_ram_left_gib` when that is less"),
    "llama_pinned_prompt_cache_mib": (512, "MiB", "the size the pinned load mode gives llama-server's prompt cache (-cram) when the RAM leaves `llama_cache_ram_left_gib` and this much: three of Mistral 5 Nano's "
                                                 "164-175 MiB entries. A size that follows what MemAvailable leaves moved with the machine's other programs, and two plans of one start "
                                                 "differed in it; the RAM leaves less than this only when the pinned mode is close to not holding, and then the cache is what it leaves "
                                                 "(0 when nothing)"),
    "llama_vulkan_max_buffer_mib": (4096, "MiB", "the largest buffer a Vulkan device of this machine allocates (the build's device->max_buffer_size, ggml-vulkan-buffers.cpp:56): the expert "
                                                 "cache keeps one bank for each expert tensor of a layer group, and a bank of the Nano's 4,500 MiB (--moe-cache-mib 9000 over its two "
                                                 "tensors) failed with 'Requested buffer size exceeds device buffer size limit' (4,717,707,264 bytes, 2026-12-18, "
                                                 "llama-next-vulkan on the RX 7900 XTX). RADV's own limit is 4 GiB; not read with vulkaninfo, but a bank of 4,064 MiB would be under it"),
    "llama_cache_cpu_share": (0.9, "fraction", "--moe-cache-cpu-share of the HIP plan in the pinned load mode: the CPU computes this share of the cache's misses while "
                                               "the card computes the rest. 50.6 tok/s with it (and -lm none, -t 14) against 43 to 44 without, on Mistral 5 Nano at "
                                               "1048576 tokens on the RX 7900 XTX: a short exploratory run, three prompts, measured in exploration and not a verdict. "
                                               "Not planned for Vulkan (no lookup within the graph there) or for the mapped mode (not measured)"),
    "llama_cache_threads": (14, "threads", "-t of the same start: the Ryzen 9 9950X has 16 cores, and the lookup within the graph needs threads that leave at least 2 "
                                           "CPUs free (docs/moe-cache.md of b13448). Passed only with a CPU share"),
    "llama_context_tokens": (32768, "tokens", "context the launcher asks llama-server for (less if the model allows "
                                              "less, more if the whole model and a larger KV cache fit the VRAM)"),
    "llama_fa_scratch_reserve_mib": (384, "MiB", "VRAM that llama.cpp's Vulkan backend keeps free when it grows the F16 copy of the K/V that a prompt's attention reads "
                                                 "(patch 0041, the default of GGML_VK_FA_SCRATCH_RESERVE_MIB). The same as display_margin_mib on purpose: the copy may "
                                                 "use what is left of vram_runtime_reserve_mib, never the desktop's margin"),
    "llama_vulkan_peak_mib": (151, "MiB", "what a llama-vulkan start holds at its peak over the terms of this table, besides the F16 copy of the K/V: 151 MiB, the larger side of overgear's "
                                          "series mvmost-on-steps (muse-glimmer Q4_K_M at 1,048,576 tokens with 5 drafts, after a prompt of 77,877 tokens, 2026-12-23): 23,305 MiB of the card "
                                          "without the copy and 23,429 with it, 167 MiB held by others, of which 22,988 are the terms and 128 the copy. It comes out of vram_runtime_reserve_mib"),
    "llama_compute_bytes_per_token": (300, "bytes", "per context token and per llama.cpp context (the target's and the "
                                                    "MTP draft's), the compute buffers' growth beside the indexer's "
                                                    "scores; measured on 1579b025, Qwen4-35B-A3B (qwen4exp), Vulkan, "
                                                    "2026-12-04: 2127 and 2150 bytes per token at -ub 512, 739 and 721 "
                                                    "at -ub 128, against 2048 and 512 for the scores; applied to models "
                                                    "with an indexer only (docs/multi-engine.md)"),
    "llama_dsv41_compute_bytes_per_token": (5032, "bytes", "per context token, the growth of the Vulkan compute buffers of a GGUF with kv source "
                                                           "layers (deepseek41), in its one llama.cpp context: DeepSeek-V4.1-Flash-1214 "
                                                           "UD-IQ1_S on 1579b025 with firemine's 36 patches, Vulkan, -fa on -ctk q4_0 -ctv "
                                                           "q4_0 -nr, -ub 512 (llama-server's default: no -ub is passed), every expert in host "
                                                           "memory, 2026-12-15 (memprobe.py): the Vulkan0 compute buffer was 2331.26, 2911.26 "
                                                           "and 4169.26 MiB at 131072, 262144 and 524288 tokens, 5032 bytes a token between "
                                                           "the last two (4640 between the first two: the growth is above that line below "
                                                           "262144 and not measured above 524288). -ub 1024 added 0.886 GiB at 524288 and "
                                                           "-ub 2048 10.2 GiB (the indexer's scores): not planned for. The K/V rows are "
                                                           "counted apart, from the header (docs/multi-engine.md)"),
    "llama_dsv41_compute_fixed_mib": (1653, "MiB", "the compute buffers of a GGUF with kv source layers (deepseek41) at no context, the line "
                                                   "of llama_dsv41_compute_bytes_per_token through 262144 and 524288 tokens (4169.26 - "
                                                   "5032 x 524288 / 2^20 = 1653 MiB; DeepSeek-V4.1-Flash-1214 UD-IQ1_S, Vulkan, -ub 512, "
                                                   "2026-12-15). More than the 768 MiB llama_workspace_mib of this machine's "
                                                   "configuration, less than its default 2048: a model with kv source layers takes the "
                                                   "larger of the two. The engine's whole VRAM at 524288 tokens with every expert in host "
                                                   "memory was 10.726 GiB: the dense weights 6301.38 MiB, K/V 450, compute 4169.26, the "
                                                   "sliding window's K 8.44 and the rotation buffers 40.25 MiB, 14 MiB more"),
    "llama_lazy_table_min_bytes": (4 << 30, "bytes", "llama.cpp (src/llama-model-loader.cpp:1191, `--lazy-mode auto`, 1579b025) reads a tensor "
                                                     "marked TENSOR_READ_LAZY row by row from the mapped file when it is larger than "
                                                     "this: `per_layer_token_embd.weight` of the architectures in "
                                                     "LLAMA_LAZY_TABLE_ARCHES is marked. DeepSeek-V4.1-Flash-1214's 105471 MiB table, "
                                                     "the load log: 'lazy read enabled'. Such a table is not RAM the start needs; a "
                                                     "smaller one is loaded as any host weights"),
    "llama_hip_workspace_mib": (965, "MiB", "VRAM llama-hip takes beyond llama-vulkan at any context, with the same arguments (Q4_K_M, "
                                            "-c 32768, MTP 3 drafts, q4_0 K/V, llama.cpp 1579b025, 2026-12-04, two pairs of runs): "
                                            "HIP was 665 MiB higher at ready and 1075 to 1084 MiB higher after the first request, "
                                            "less the 120 MiB by which its compute buffers differ at 32768 tokens (192 + 181 against "
                                            "148 + 105 MiB), which llama_hip_compute_bytes_per_token counts. Vulkan places what "
                                            "does not fit in system memory; HIP does not (cudaMalloc failed): a start that overflows "
                                            "the card ends there (docs/multi-engine.md)"),
    "llama_hip_compute_bytes_per_token": (1900, "bytes", "per context token and per llama.cpp context, what llama-hip's compute "
                                                         "buffers grow by beyond llama-vulkan's: its MTP draft context's buffer was "
                                                         "181 MiB at 32768 tokens and 1056.75 MiB at 262144 (the allocation that "
                                                         "failed; -ub 512, Q4_K_M), 4003 bytes a token against Vulkan's 2150, "
                                                         "an excess of 1853. Measured at -ub 512 on the draft's context only, so "
                                                         "taken as independent of -ub and the same in the target's; applied to "
                                                         "every model with K/V rows, an indexer or none: huihui's Qwen3.5-4B (no indexer) took 1,429 MiB more on HIP "
                                                         "than on Vulkan at 262144 tokens, 965 + 1,853 bytes x 262144 (1,428), and a pair with an MTP head 1,539 to 1,710 "
                                                         "at 131072 in its two contexts. A GGUF with the K/V heads of each block has its own terms "
                                                         "(llama_nemochonk_hip_target_row_bytes)"),
    "llama_mtp_draft_tokens": (1, "tokens", "draft length for a GGUF with an MTP head. Qwen4-35B-A3B on the RX 7900 XTX "
                                            "(llama.cpp 1579b025, Vulkan, 2026-12-04): 1 draft beat 2 on Italian by 9 to "
                                            "12 %; on English 2 was 6 % better for UD-Q3_K_XL and 1 was 2 % better for "
                                            "UD-IQ3_S; 3 drafts were slower than 2 by 13 % (English) and 9 % (Italian). "
                                            "Qwen3.6-35B-A3B and Qwen3.8-27B (50e3e3e4) had measured 3 above the model "
                                            "card's 2 by 2.6 to 8 % (docs/amd-rdna3.md)"),
    "llama_dflash2_draft_tokens": (3, "tokens", "draft length for a DFlash2 drafter (--spec-draft-n-max), at most the drafter's block "
                                                 "size less one. Qwen4-35B-A3B UD-IQ3_S-heretic with the RadixArk drafter in Q8_0 on the "
                                                 "RX 7900 XTX (llama.cpp q4-dflash lab build on 1579b025, Vulkan, 524288 tokens, "
                                                 "2026-12-05, n = 10 runs per cell, against MTP 1 draft): code 303.8 tok/s against "
                                                 "221.7 (+37 %), the calibration prompt 215.3 against 207.3 (+3.9 %), Italian 132.6 "
                                                 "against 178.3 (-25.6 %), a 89516-token prompt 156.9 against 168.0 (-6.6 %). 2 drafts: "
                                                 "264.9 on code (+19.5 %), 223.8 on the calibration prompt (+8.0 %), Italian -21.3 %; "
                                                 "7 drafts lost on every prompt but code"),
    "llama_dflash2_context_mib": (353, "MiB", "VRAM a DFlash2 drafter takes beyond its weights: its own context (a window of 2048 "
                                              "positions of K/V, 12 MB) and compute buffers. Qwen4-35B-A3B UD-IQ3_S-heretic at -c 524288 "
                                              "-ub 256 (Vulkan, 2026-12-05): 22.31 GB without drafts, 23.47 GB with the BF16 drafter "
                                              "(790.5 MB of tensors) and 23.22 GB with the Q8_0 one (539.9 MB): 0.37 GB more than the "
                                              "tensors in both. Measured at 524288 tokens only and counted the same at every context "
                                              "(the window does not grow with it); the MTP head costs 1.62 GB over no drafts there"),
    "llama_dspark_draft_tokens": (5, "tokens", "draft length for a DSpark drafter (--spec-draft-n-max), at most what its block allows. DeepSeek-V4.1-Flash UD-IQ1_S with "
                                                "Unsloth's drafter in Q8_0 (block 5) on the RX 7900 XTX (llama.cpp 1579b025, Vulkan, 524288 tokens, the experts of both in the host "
                                                "memory and the target's read from the NVMe disk, 2026-12-31, one run of each start, 3 prompts of a kind, 256 tokens): with the floor of "
                                                "0.6 on a draft's probability, 5 drafts gave code 14.30 tok/s and Italian 10.81, 3 gave 13.15 and 10.75, no drafts 10.08 and 10.62; "
                                                "3 drafts with no floor lost on Italian (9.21)"),
    "llama_dspark_context_mib": (2097, "MiB", "VRAM a DSpark drafter takes beyond its weights on the card: its own context and buffers, and what the target's compute buffers grow by to "
                                              "give it the layers it reads. DeepSeek-V4.1-Flash UD-IQ1_S at -c 524288, -ub 512 (llama.cpp 1579b025, Vulkan, 2026-12-31): 20,359 MiB on the "
                                              "card without drafts and 23,173 with Unsloth's Q8_0 drafter, 2,814 more, of which 717 are its tensors without the experts (-cmoed). Measured "
                                              "on one model at one context and one -ub, and counted the same at every other"),
    "llama_swa_mask_row_bytes": (2, "bytes", "per context token and per micro-batch row (-ub) of the target's context, what the compute buffers grow by for a GGUF with sliding-window layers "
                                             "(`<arch>.attention.sliding_window` and a per-layer `sliding_window_pattern`): the F16 mask of the full-attention layers' K/V, n_kv x n_ubatch x 2 bytes, and "
                                             "nothing else grows with the context. Muse-Glimmer-1.5-30B-Heretic Q4_K_M (muse-glimmer, 52 layers, 13 of them full attention), llama.cpp 1579b025, Vulkan, "
                                             "`-fa on -ctk q4_0 -ctv q4_0`, the target alone at -lv 4 (2026-12-21): the Vulkan0 compute buffer was 427.52 MiB at -c 262144 and 1195.52 at 1048576 with -ub "
                                             "512, +768 MiB for +786,432 cells, 1,024 bytes a cell, 2 x 512; 1716.09 MiB at -c 262144 with -ub 2048, 692.09 MiB of fixed part and 1,024 MiB for 262,144 "
                                             "cells, 4,096 bytes a cell, 2 x 2048. The same mask (F16 with flash attention, src/llama-graph.cpp:44 of 1579b025) is what every row costs, in each of its "
                                             "llama.cpp contexts, a model with no terms of its own: Qwen3.5-4B Q8_0 with no drafts grew by 1,024 bytes a token beside its K/V at -ub 512, from "
                                             "5,964,390,400 bytes at 131072 tokens (the file with a head, `spec` 0) to 7,306,575,872 at 262144 (Huihui's, the same tensors without it; overgear's arms of "
                                             "2026-12-08 and 12-17)"),
    "llama_swa_compute_fixed_mib": (171.52, "MiB", "the compute buffers' fixed part at -ub 512 for a GGUF with sliding-window layers, in place of `llama_workspace_mib`'s assumed 2048: 427.52 MiB at -c "
                                                   "262144 less the 256 MiB that the mask takes there (`llama_swa_compute_fixed_2048_mib` has the second point), the same measurement as "
                                                   "`llama_swa_mask_row_bytes` (muse-glimmer Q4_K_M, 1579b025, Vulkan, 2026-12-21). Between -ub 512 and 2048, the largest that llama-server has "
                                                   "(`LLAMA_BATCH`), the matrix takes the line through the two points (the buffers' activations are a number of bytes for each row of the micro-batch, "
                                                   "53.4 for each value of the hidden size); under 512, where nothing was measured, it takes this value (the line followed down would give 41 MiB at -ub "
                                                   "128). Measured on one model, whose hidden size is 6656: another GGUF with the sliding-window pattern key is charged the same, and a wider one takes "
                                                   "more, which comes out of the runtime reserve"),
    "llama_swa_compute_fixed_2048_mib": (692.09, "MiB", "the same at -ub 2048: the Vulkan0 compute buffer of 1716.09 MiB at -c 262144 less the 1,024 MiB of the mask "
                                                        "(muse-glimmer Q4_K_M, 1579b025, Vulkan, 2026-12-21). 0.339 MiB a row of -ub against 171.52 MiB at 512, so the line "
                                                        "passes through about -2 MiB at -ub 0"),
    "llama_dflash2_swa_context_mib": (807, "MiB", "VRAM the DFlash2 drafter of a sliding-window target takes beyond its file at -ub 512, in place of `llama_dflash2_context_mib`'s 353 "
                                                  "(the buffers do not grow with -c, and they grow with -ub): the card's VRAM when ready less the target's own (the llama.cpp "
                                                  "memory breakdown printed before the drafter loads) less the drafter's 1,883,980,192 bytes (1796.7 MiB, the INT4-Q4_K file, block "
                                                  "16, `--spec-type draft-dflash2 -md F -ngld all --spec-draft-n-max 5`, muse-glimmer Q4_K_M, 1579b025, Vulkan, 2026-12-21): "
                                                  "18.960 GiB with 16,811 MiB at -c 262144 and 22.452 GiB with 20,387 MiB at -c 1048576, 807 MiB both (the idle card's 0.036 GiB "
                                                  "and the 3 MiB by which the breakdown's lines fall short of its own sum are in it: a margin). The 353 MiB were measured with a "
                                                  "drafter of 540 MB at -ub 256, and are under this one's at 512. One model and one drafter (hidden size 6656, 1.88 GB): the "
                                                  "drafter of another is charged the same, and a larger one takes more beyond its file"),
    "llama_dflash2_swa_context_2048_mib": (2844, "MiB", "the same at -ub 2048: 22.224 GiB ready at -c 262144 with a target of 18,116 MiB, 2844 MiB beyond the file (muse-glimmer "
                                                        "Q4_K_M, 1579b025, Vulkan, 2026-12-21; -ub 2048 at 524288 and 1048576 tokens filled the card and spilled). Between -ub 512 and "
                                                        "2048 the matrix takes the line through the two points: the one other start, -ub 1024 at -c 524288 (21.255 GiB ready, about 1,280 "
                                                        "MiB by the target's terms), is under it (1,486), as a convex growth is. Under -ub 512 it is the value of 512; llama-server has no -ub "
                                                        "past 2048 (`LLAMA_BATCH`)"),
    "llama_measured_margin_mib": (256, "MiB", "VRAM that stays free beside a start whose use of the card was measured (the registry's `measured_memory`), in place of the runtime reserve and "
                                              "the desktop's margin, for as much as a start that held took (muse-glimmer Q4_K_M at 1048576 tokens, llama-vulkan: a peak of 22.59 GiB "
                                              "with no allocation in system memory, which the two margins refused with 819 MiB held by others, 2026-12-21). Chosen, not measured: the "
                                              "room for what the desktop takes after the reading"),
    "strata_ram_left_gib": (24, "GiB", "RAM kept for the system: Strata's budget is the RAM less 24 GB "
                                       "(engines/README.md), applied here to MemAvailable"),
    "strata_conversation_cache_mib": (8192, "MiB", "RAM, out of strata_ram_left_gib, for conversations Strata parks "
                                                   "when a request switches to another (--conversation-cache-mib): "
                                                   "coming back to a parked 20K-token one took 0.9-1.9 s instead of "
                                                   "4.6-6.5 s (docs/amd-rdna3.md); none when experts spill to disk"),
    "strata_spill_ram_left_gib": (10, "GiB", "RAM kept for the system when part of the experts is read from the disk "
                                             "(direct reads, no file cache to feed): the engine's ~4.3 GiB beside its "
                                             "budget and ~6 GiB for the rest; every GiB more of budget measured faster "
                                             "(docs/amd-rdna3.md)"),
    "strata_spill_context_tokens": (131072, "tokens", "largest suggested Strata context when part of the experts is "
                                                      "read from the disk: the KV cache's VRAM holds experts instead "
                                                      "(262144 -> 65536 gave 590 expert slots, docs/amd-rdna3.md)"),
    "strata_min_budget_gib": (8, "GiB", "smallest resident budget of Strata's upstream installer"),
    "strata_resident_headroom_gib": (4, "GiB", "headroom the engine keeps beside --resident-budget-gib (generate.cpp)"),
    "inkling_decode_tok_s": (107.6, "tok/s", "measured on 2026-11-29 on the RX 7900 XTX by the launcher's quick suite: "
                                             "Inkling-2-Mini UD-Q4_K_XL (17.6 GB, whole in VRAM) on upstream v0.2.23 with "
                                             "firemine's four patches and the DFlash 2 drafter. The suite's prompt is "
                                             "prose, which DFlash 2 slows (113.0 without a drafter on v0.2.21); code runs "
                                             "about 1.5 times faster. The same number for every build and machine, so "
                                             "optimistic when experts stay in RAM (docs/multi-engine.md)"),
    "inkling_prefill_tok_s": (2425.0, "tok/s", "measured on 2026-11-24 on the RX 7900 XTX: the engine's prefill bench at "
                                               "2K tokens, UD-Q4_K_XL"),
    "inkling_context_tokens": (262144, "tokens", "upper bound of the --max-context suggested for strata-inkling: started "
                                                 "and measured at 262144 on the RX 7900 XTX; the model's trained 1048576 "
                                                 "and the KV arithmetic of docs/multi-engine.md bound it, not "
                                                 "context_cap_tokens"),
    "inkling_workspace_mib": (1240, "MiB", "upstream's VRAM_DRIVER_GB, 1.30 GB: runtime and working buffers beside the "
                                           "weights (strata_control/inkling_fit.py)"),
    "inkling_ram_left_gib": (6, "GiB", "RAM kept for the system beside the experts held in RAM: upstream's OS_RESERVE_GB "
                                       "4.5 and FREE_RAM_MARGIN_GB 1.5 (strata_control/inkling_fit.py)"),
    "strata_q4_decode_tok_s": (160.0, "tok/s", "measured on 2026-12-04 on the RX 7900 XTX with strata-q4 (upstream Strata v0.2.26, "
                                              "q4_lite): Qwen4-35B-A3B UD-Q3_K_XL-heretic with every expert in the VRAM cache (10240 "
                                              "of 10240), K/V q4_0 streamed at a 524288 context, MTP drafts --spec 4, the launcher's "
                                              "quick prompt (English): 160.05 [159.99-161.48] and 160.94 [158.51-161.11] tok/s; "
                                              "Italian prose 133.3. The same number for every Qwen4-35B-A3B file, before the cost of "
                                              "the experts the VRAM cache does not hold (strata_q4_miss_ms)"),
    "strata_q4_context_tokens": (1048576, "tokens", "the --max-context suggested for strata-q4, in place of context_cap_tokens (which stays "
                                                    "the cap of the other engines: llama.cpp would take UD-IQ3_S to 1,048,576 tokens with its "
                                                    "experts in RAM, 86.5 and 52.7 tok/s against 205.9 to 208.9 and 182 at 524288): the trained length of "
                                                    "Qwen4-35B-A3B (max_position_embeddings 1048576, native, no YaRN), further bounded by "
                                                    "the VRAM beside the dense part. Started and measured through the launcher on "
                                                    "2026-12-05: UD-Q8_K_XL at 1,048,576 tokens, ready in 158.2 s, MemAvailable 6129 MiB at "
                                                    "its lowest (5.99 GiB, against 10,393 to 10,523 MiB at 524288), Italian decode 104.4 "
                                                    "(frozen prompt) and 108.5 (ten unseen) tok/s"),
    "strata_q4_miss_ms": (4.7, "ms", "decode time added per token when none of the experts is in the VRAM cache, from the line "
                                     "through two measured files: UD-Q3_K_XL (all 10240 cached) 161 tok/s and UD-Q8_K_XL (4961 of "
                                     "10240, 48 %) 116 tok/s on the quick prompt (103 to 117 over three runs, 2026-12-04). The decode hit rate of "
                                     "the Q8 was 93 to 99 % because the prompts repeat: a lower rate than the cache's share would "
                                     "cost more"),
    "strata_q4_workspace_mib": (2500, "MiB", "VRAM the engine uses before it sizes the expert cache, beside the file's dense weights "
                                            "and the K/V cells and index rows of the context: the MTP layer (525 to 528 MiB with "
                                            "its experts as the file has them, 909 to 912 MiB converted to Q8_0), activations and "
                                            "prompt buffers. Fitted to two starts at 524288 tokens on 2026-12-04: "
                                            "2636 MiB (UD-Q3_K_XL) and 2414 (UD-Q8_K_XL) of 'expert cache auto: N GiB free'; the model "
                                            "predicts 4933 slots for the Q8 where the engine took 4961"),
    "strata_q4_vram_reserve_mib": (512, "MiB", "the --vram-reserve-mib of the measured runs: VRAM the expert cache leaves free "
                                               "(the engine sizes the cache from the VRAM that is free when it starts, so the desktop's own use is already out of "
                                               "it: the matrix takes what the other clients hold off the card in its arithmetic and keeps this flag; "
                                               "display_reserve_mib replaces it only when the card's use cannot be read and a display is on the card)"),
    "strata_q4_after_cache_mib": (261, "MiB", "what the engine takes off the free VRAM besides the reserve and the draft head's rows "
                                              "when it sizes the expert cache: 256 MiB 'for what is allocated after the cache' and "
                                              "5 MiB of the draft head's buffers (its log, both starts of 2026-12-04)"),
    "strata_q4_workspace_dflash2_mib": (2171, "MiB", "strata_q4_workspace_mib with the DFlash2 drafter in place of the MTP layer: the same "
                                                      "card held 4821 experts with DFlash2 (544 MiB) and 4718 with the MTP layer "
                                                      "(911 MiB) at 1,048,576 tokens (the engine's logs of 2026-12-05): 103 slots of "
                                                      "3.19 MiB, 329 MiB, less than the MTP layer's workspace"),
    "strata_q4_resident_lent_slots": (660, "slots", "experts the resident RAM mode holds in RAM beside the ones the VRAM cache does not hold: "
                                                    "the prompt path lends that many cache slots to prefill and each lent expert keeps "
                                                    "its RAM copy. Fitted to the engine's two lines of 2026-12-05 at 1,048,576 tokens: "
                                                    "'19.24 GiB of experts in RAM' with 4718 in the cache and '18.92 GiB' with 4821 "
                                                    "(3.19 MiB an expert: 10240 - 4718 + 660 and 10240 - 4821 + 660 experts)"),
    "strata_q4_resident_other_gib": (4.1, "GiB", "what the engine in the resident RAM mode holds as anonymous memory beside its experts "
                                                 "in RAM, the PLE table and the pinned K/V: its RssAnon at ready, 50,429 MiB (49.25 GiB; "
                                                 "the lab's tables are in MiB), less 19.24 + 20.27 + 5.63 GiB = 4.11 GiB (UD-Q8_K_XL, MTP, "
                                                 "1,048,576 tokens, speed/STEP2.md 9.1: 50,429 and 50,480 MiB at ready and at the end). "
                                                 "The launcher's starts of 2026-12-05 hold it: RssAnon 50,423 MiB at 1,048,576 tokens and "
                                                 "46,104 to 46,115 MiB at 524288, where the model counts 0.6 GiB more (it takes 660 lent "
                                                 "slots at every cache size)"),
    "strata_q4_conversation_cache_mib": (2048, "MiB", "the --conversation-cache-mib of the resident RAM mode: RAM for conversations "
                                                      "the engine parks when a request switches to another. The engine sizes it from "
                                                      "MemAvailable when no size is given (5632 MiB in the lab's baseline), which the "
                                                      "anonymous PLE table does not leave; 2048 is what every measured resident run used. "
                                                      "Not counted in the RAM the engine holds at ready (the cache fills as conversations "
                                                      "are parked and no run filled it): a full cache takes this much of the margin"),
    "strata_q4_ram_left_gib": (6, "GiB", "RAM the resident RAM mode should leave free beside what the engine holds at ready (its experts in "
                                         "RAM, the PLE table, the pinned K/V and its other memory). Measured over every "
                                         "completed resident run of 2026-12-05: MemAvailable at its lowest 4995 to 7513 MiB (4.9 to 7.3 "
                                         "GiB) on a 59.9 GiB machine, 6129 MiB (5.99 GiB) for the launcher's start at 1,048,576 tokens; the "
                                         "kernel then works the margin all the time (64,000 pages swapped out in one arm, never the table). "
                                         "Starts burst into swap in seconds: 2 of the lab's 8 without the page cache of the model dropped "
                                         "(+2.6 and +4.2 GiB), none of its 2 with it, 1 of the verification harness's 15 with it (+7.7 "
                                         "GiB), none of the launcher's 9. Below it the row warns"),
    "strata_q4_ram_floor_gib": (3, "GiB", "the least RAM the resident RAM mode may leave free: below it the row is not eligible (the "
                                          "start would swap the engine's own memory). The lab's guard killed an engine below 3 GiB "
                                          "of MemAvailable or when the swap grew by 2 GiB, and the engine's own memory guard "
                                          "floors at 2560 MiB; the launcher's memory guard stops a resident start at 2560 MiB or a swap "
                                          "growth of 2048 MiB (`firemine/engines/strata_q4.py` GUARD_*); no run was measured below 4.9 GiB"),
    "strata_nemochonk_decode_tok_s": (86.7, "tok/s", "measured on 2026-12-18 on the RX 7900 XTX with the engine's own benchmark (strata-nemochonk, pull request 10138 at "
                                                     "8014537d): Mistral 5 Nano MXFP4_MOE (Heretic), --ctx 1048576 --kv q4_0 --mtp 1 (depth 3), --cpu-threads 12, 144 of 512 "
                                                     "experts a layer in VRAM (28 %), prompts of 512, 4096 and 16384 tokens, two runs each: 83.25, 92.24, 89.11, 87.04, 84.28 and "
                                                     "86.41 tok/s, median 86.7. An exploration, not a verdict; another share of experts in VRAM is not extrapolated"),
    "strata_nemochonk_decode_nomtp_tok_s": (72.5, "tok/s", "the same benchmark with drafts off (--mtp 0, 159 of 512 experts a layer in VRAM, 31 %): 72.28, 77.39, 73.16, 72.48, "
                                                           "72.47 and 72.34 tok/s, median 72.5. The launcher always drafts; this is the row of a start with spec 0"),
    "strata_nemochonk_prefill_tok_s": (677.0, "tok/s", "prompt reading of the same runs, the five of six that are not the first (the first run reads 512 tokens cold: 271): 590.31, "
                                                       "675.24, 676.78, 796.43 and 814.46 tok/s, median 677 (the line of 4096 and 16384 tokens only: 675 to 814)"),
    "strata_nemochonk_context_tokens": (1048576, "tokens", "the --max-context suggested for strata-nemochonk: the model's trained length (nemochonk.context_length 1048576), which "
                                                            "stays unless the user asks for less; the engine's own --ctx default is 8192, so the launcher always passes one. "
                                                            "Started and benchmarked at 1,048,576 tokens with q4_0 K/V on 2026-12-18"),
    "strata_nemochonk_chunk_tokens": (2048, "tokens", "the prefill chunk the launcher passes as --chunk, so that the memory it plans is the memory the engine takes: 2048 since patch 0005 "
                                                      "(overgear's series read1 of 2026-12-21: prompts read +78 to +84 % with the patch at 2048 against the engine of 0001 to 0004 at 1024, "
                                                      "the decode no slower; the engine of 0005 alone read +7 to +9 % at 2048 against 1024, one load each: lab/work/bench/f1024-12.log "
                                                      "and f2048-12.log); the engine alone picks 1024 for a 24 GiB card (nc_engine.cu:3433-3464)"),
    "strata_nemochonk_spec": (3, "tokens", "the MTP draft depth of the launcher's start (--mtp-depth): the engine's own default (nc_engine.hpp mtp_depth 3, 1 to 5), which "
                                           "every benchmark of 2026-12-18 used. 0 is no drafts; a file without the MTP block has none"),
    "strata_nemochonk_vram_reserve_mib": (384, "MiB", "the engine's --vram-reserve-gb default, 0.375 GiB (nc_engine.hpp:32): VRAM it leaves free when it sizes its expert slots "
                                                      "(as for strata-q4, the desktop's use comes off the card in the row's arithmetic and this flag stays; "
                                                      "display_reserve_mib replaces it only when the card's use cannot be read and a display is on the card)"),
    "strata_nemochonk_runtime_mib": (323, "MiB", "VRAM the card has that the engine does not see free when it sizes its slots: the HIP runtime's own. The other clients' use is not in "
                                                 "it (the row counts what the card holds for them, as the engine sees only what is free): the starts had 27 MiB of them (26.65 MiB in the "
                                                 "`vram_before` of the same machine's launcher start of 2026-12-19 00:05), so the fitted 350 MiB less those 27. Fitted "
                                                 "to the three starts of 2026-12-18 (Mistral 5 Nano MXFP4_MOE, whose logs give the slots): 205 of 512 a layer in 28 layers with "
                                                 "bf16 K/V at 33,024 tokens, 159 with q4_0 at 1,048,576 and 144 of 29 layers with drafts: with the file's dense bytes, the K/V "
                                                 "arithmetic and the workspace and chunk constants, 350 MiB (323 and the 27) gives 205.8, 159.2 and 144.6 slots, which the engine rounds down to what "
                                                 "it took, and with the chunk changed to 256 and 4096 tokens (drafts on) 148.4 and 127.8 of the 148 and 126 it took. The card's "
                                                 "24,560 MiB less this, the reserve and the other terms is what the experts get"),
    "strata_nemochonk_workspace_mib": (318, "MiB", "VRAM the engine takes beside the dense weights, the K/V cache and the chunk's buffers (nc_engine.cu:3519-3600 and "
                                                   "3778-3830): the recurrent layers' state, the prefill dequantization scratch of the largest dense matrix, the indexer's top-k "
                                                   "and the logits. The log's 'dense' (which holds the K/V cache) of the two starts without drafts, less the file's dense bytes "
                                                   "(4.277 GiB) and the K/V cache arithmetic: 0.318 GiB (bf16, 33,024 tokens) and 0.273 (q4_0, 1,048,576), taken as 318 MiB "
                                                   "(the printed figures have two decimals)"),
    "strata_nemochonk_chunk_kib_per_token": (276, "KiB", "VRAM of the engine's buffers a token of the prefill chunk costs (the Tmax x ... buffers of nc_engine.cu:3478-3562: the "
                                                         "wide residual streams, the mixers' projections, the experts' latent and intermediate activations), with patch 0005: the "
                                                         "'kv+scratch' of its log less the indexer's scores (32 rows of 4 bytes a context token, 0.125 GiB at 1,048,576 tokens) was "
                                                         "0.305 GiB at --chunk 1024 and 0.575 at 2048 (lab/work/bench/f1024-12.log and f2048-12.log of 2026-12-20, and the arms "
                                                         "ncpp1 and ncpp2 of overgear's series read1 at 2048: 1,048,576 tokens, q4_0, drafts, all elastic at --kv-init 32768; an "
                                                         "elastic start logs the same kv+scratch as one that is not, as the engine before 0005 logged 0.57 at 1024 in read1's "
                                                         "arms ncinst1 and ncinst2 and on 2026-12-18): the line through the two, 276 KiB a token (266 to 287 within the "
                                                         "log's two decimals) and 36 MiB, the intercept being in the workspace as the 29 MiB of the line before. Patch 0005 "
                                                         "makes the experts' activations share a block with the mixers' inputs. The engine before it cost 437 KiB a token "
                                                         "(0.135 GiB at --chunk 256, 0.445 at 1024 and 1.735 at 4096, the three starts of 2026-12-18 that changed the chunk: the "
                                                         "line through the first and the last); the starts of 2026-12-18 that strata_nemochonk_runtime_mib is fitted to are "
                                                         "that engine"),
    "strata_nemochonk_dequant_floor_mib": (72, "MiB", "the prefill dequantization scratch that the engine allocates whatever the chunk (nc_engine.cu:3778-3830, max(the largest dense matrix, "
                                                      "2 x chunk x its widest io)): the largest dense matrix of Mistral 5 Nano, 12288 x 3072 values, in bf16: 72 MiB. Under "
                                                      "it the chunk does not change the scratch"),
    "strata_nemochonk_dequant_kib_per_token": (60, "KiB", "what a chunk token adds to that scratch once 2 x chunk x (12288 + 3072) bf16 values pass the floor above: 60 KiB a token, "
                                                         "so 168 MiB more at --chunk 4096 (the log's 'dense' went from 9.65 to 9.81 GiB with the chunk from 1024 to 4096, "
                                                         "and 9.63 at 256)"),
    "strata_nemochonk_mtp_chunk_kib_per_token": (24, "KiB", "what a chunk token costs the MTP block's own buffers (d_mtp_concat 2H, d_mtp_x and d_mtp_res, H values each, in bf16: "
                                                           "nc_engine.cu:3765-3768), counted only with drafts"),
    "strata_nemochonk_mtp_workspace_mib": (191, "MiB", "VRAM the MTP block takes beyond its dense weights and its K/V layer: the state history of the 32 recurrent layers that "
                                                       "a verified draft needs to roll back (6 copies, 144 MiB by nc_engine.cu:3679-3682) and its buffers. The log of the start "
                                                       "with drafts: 'dense' 9.65 GiB, less 4.277 GiB of dense weights, 0.083 GiB of the block's own weights, the 9 attention "
                                                       "layers' K/V (4.781 GiB) and 0.31 GiB of workspace = 0.209 GiB, less the 24 MiB of its chunk buffers that strata_nemochonk_mtp_chunk_kib_per_token "
                                                       "counts at 1024 tokens"),
    "strata_nemochonk_min_slots": (32, "experts", "the least experts a layer the VRAM must hold (of 512, 6 %) for the row to be eligible: below it the card serves almost "
                                                  "no expert and the engine becomes a CPU engine. Assumed; the lowest share started was 28 % (144 of 512)"),
    "strata_nemochonk_engine_ram_gib": (0.5, "GiB", "anonymous RAM the engine and its server hold beside the experts and token_embd.weight: the staging buffers (cudaMallocHost, "
                                                    "about 0.2 GiB at chunk 1024), the prefix checkpoints of the recurrent state (five of 27 MiB, each made when a prompt is "
                                                    "read), the tokenizer, the CPU pool, the HIP "
                                                    "runtime and the Python server. Measured through the launcher on 2026-12-19 (Mistral 5 Nano MXFP4_MOE, --ctx 1048576 --kv q4_0, "
                                                    "drafts on, --cpu-threads 12): the engine's RssAnon at ready was 47.5 GiB, the log's 'Host RAM experts' 46.22 GiB and "
                                                    "token_embd.weight 0.80, 0.48 GiB beyond them (AnonPages grew 48,793 MiB from 1,308 to 50,101, MemAvailable fell from 56,141 to "
                                                    "7,454 MiB, where the row with this term leaves 7.3 GiB); the 2.0 GiB assumed before the first start was 1.5 GiB over. One start"),
    "strata_nemochonk_ram_left_gib": (5, "GiB", "RAM that must stay available after what the engine holds (the experts of every MoE block, anonymous memory the kernel cannot "
                                                "evict: 44.62 GiB without drafts and 46.22 with the MTP block's, the log's 'Host RAM experts'; token_embd.weight, which it reads "
                                                "into RAM; its other memory). The user decided on 2026-12-18 that Nano may leave about 6 GiB free, and the llama.cpp exploration's "
                                                "pinned start left 5.8 to 6.1 GiB; 5 GiB is below that. The user's to set (config cost)"),
    "comfyui_workspace_mib": (6144, "MiB", "assumed: VRAM an image or video engine (ComfyUI, sd-server) needs beside "
                                           "the largest model file it loads (activations, the VAE's decode); peaks "
                                           "measured in docs/amd-rdna3.md"),
    "comfyui_ram_left_gib": (8, "GiB", "assumed: RAM kept for the system beside an image or video engine's copies of "
                                       "the model files"),
    # To update from a later measurement: never less than the highest RssAnon of a run whose clips all passed, rounded up to a whole GiB
    "comfyui_staged_ram_gib": (8, "GiB", "measured: the anonymous memory of a ComfyUI built with ComfyUI-GGUF 0004 and 0005, whose GGUF "
                                         "weights stay on their file pages (the kernel may drop them; the engine reads them again from the "
                                         "disk) and reach the card through two pinned 64 MiB buffers filled by pread: the RAM it holds in "
                                         "place of copies of the GGUF files. LTX-2.5 Q8_0 with its Gemma4-12B Q8_0 encoder on 2026-12-22, "
                                         "12 clips in one engine, 11 with a new prompt, 4 with a start image, none with subjects (squad 1, "
                                         "prove/20261222-025400-cura-mmap2): RssAnon 2.35-2.47 GiB after the first DiT load, 5.18-6.09 "
                                         "GiB at the clips' ends, highest 6.94 GiB (read 10 times a second); the same 12 clips under the "
                                         "squeeze of comfyui_staged_cache_gib: 5.16-6.31 GiB at the clips' ends, highest 7.15 GiB. "
                                         "Rounded up to 8 GiB. The "
                                         "peak holds the engine's copies of the VAEs and the upscaler, which the memory gate therefore "
                                         "does not count again; no LoRA was loaded in either run, so the gate counts LoRA files on top"),
    # The page cache that a run whose clips passed held the engine to: never less than the cap of such a run
    "comfyui_staged_cache_gib": (4, "GiB", "measured: the file-page cache the engine's scope was held to in the squeeze run "
                                           "prove/20261222-041316-stretta-cura-mmap2b (squad 1, banco/stretta.sh: cold page cache at the "
                                           "start, then from the first DiT load the page cache charged to the engine's scope kept at most "
                                           "4096 MiB by memory.reclaim every 0.5 s), under which 12 of 12 LTX-2.5 clips passed in one "
                                           "engine on 2026-12-22 (no reload, none of the weights copied to the card from file pages; 11 "
                                           "with a new prompt, 4 with a start image): RssAnon at most 7.15 GiB, the scope's memory.current "
                                           "at most 12.50 GiB, MemAvailable at least 12.27 GiB, 176-264 s a clip. A ComfyUI built with "
                                           "ComfyUI-GGUF 0004 and 0005 needs this much RAM for its GGUF files' pages beside "
                                           "comfyui_staged_ram_gib"),
}

# K/V bytes per token and attention layer by generate.cpp --kv, 2 heads x 256 values for K and V (layer.cpp
# kv_pool_bytes, kv_q8.hpp, kv_q4.hpp). The MTP drafter keeps one more such layer, int8 when the others are k8v4.
STRATA_KV_CELL_BYTES = {"int8": 2 * 2 * 256 + 32, "k8v4": 816, "q4_0": 2 * 2 * 256 // 32 * 18, "fp16": 2 * 2 * 256 * 2}
# Beside the K/V, always in VRAM: per token and attention layer the pooled FP32 indexer key (one 128-float key per 4
# tokens) and the page table byte (layer.cpp qsa_state_bytes); per token once, the rope table (32 cos/sin pairs of
# floats) and the score buffers.
STRATA_INDEX_CELL_BYTES = 128 + 1
STRATA_TOKEN_BYTES = 256 + 4 + 6
STRATA_KV_RESIDENT_MIN = 20480  # generate.cpp --kv-resident: the fewest cells per layer it keeps in VRAM

# upstream Strata's engine/include/strata/artifact/gguf_reader.hpp Qwen4ExpGuard
STRATA_GEOMETRY = {"layers": 48, "hidden_size": 2560, "num_attention_heads": 24, "num_key_value_heads": 2}
STRATA_GEOMETRY_KEYS = {"layers": "qwen4exp.block_count", "hidden_size": "qwen4exp.embedding_length",
                        "num_attention_heads": "qwen4exp.attention.head_count",
                        "num_key_value_heads": "qwen4exp.attention.head_count_kv",
                        "num_experts": "qwen4exp.expert_count",
                        "num_experts_per_tok": "qwen4exp.expert_used_count"}
# upstream Strata's engine/src/kernels/cuda/iq_kernels.cu STRATA_GU_FMTS / STRATA_D_FMTS intersected with is_iq
STRATA_GATE_UP = {"IQ2_XXS", "IQ2_XS", "IQ3_XXS", "IQ3_S", "IQ2_S", "IQ4_XS", "IQ1_M", "Q2_0", "Q4_K",
                  "Q5_K", "Q5_0", "Q4_0", "Q4_1", "Q8_0"}
STRATA_DOWN = {"IQ4_NL", "IQ4_XS", "Q2_0", "Q5_1", "Q5_0", "Q4_0", "Q4_1", "Q8_0"}
STRATA_TESTED_EXPERTS = {512, 256}  # Flash-Next and its Coder variant
STRATA_QSA_INTERVAL = 4  # every 4th layer is full attention (include/strata/core/layout.hpp)


def constants(overrides: dict | None = None) -> dict:
    values = {name: spec[0] for name, spec in COST_CONSTANTS.items()}
    for name, value in (overrides or {}).items():
        if name in values and isinstance(value, (int, float)) and not isinstance(value, bool):
            values[name] = value
    return values


@dataclass
class Context:
    """What the evaluators need besides the descriptor."""

    hardware: dict
    builds: dict
    costs: dict
    gpu_index: int = 0
    options: dict = field(default_factory=dict)

    @property
    def gpu(self) -> dict:
        return select_gpu(self.hardware, self.gpu_index) or {}

    @property
    def vram_bytes(self):
        total = self.gpu.get("vram_total_mib")
        return None if total is None else total * MIB

    @property
    def display(self) -> bool:
        return bool(self.gpu.get("display_connected"))

    @property
    def ram_available_bytes(self):
        value = self.hardware.get("ram_available_mib")
        return None if value is None else value * MIB

    @property
    def others_mib(self):
        """What the other clients of the card (the desktop, a program of the user's) hold of its VRAM now, in MiB: the card's memory in use,
        less the launcher's own engine (`hardware.with_engine_ram` takes it off before a decision). None when the card's use cannot be read."""
        used = self.gpu.get("vram_used_mib")
        return None if used is None else max(0, int(used))

    def desktop_reserve_mib(self) -> int:
        """The VRAM that a llama.cpp, strata-inkling or media row leaves to the other clients of the card: what they hold now plus
        `display_margin_mib`, whether or not a connector says a display is connected (the desktop was on the card with the flag false on
        2026-12-08, and absent from it with the flag true). `display_reserve_mib` stands only when the card's use cannot be read and a
        display is connected, and 0 when neither is known."""
        held = self.others_mib
        if held is not None:
            return held + int(self.costs["display_margin_mib"])
        return int(self.costs["display_reserve_mib"]) if self.display else 0

    def strata_reserve(self, own_mib: int) -> tuple:
        """(the `--vram-reserve-mib` a Strata engine is started with, the VRAM the card does not have free when it sizes its expert cache). The Strata
        engines size the cache from the VRAM that is free when they start (the desktop's is already taken) less their own reserve, so with a reading
        the flag stays the engine's own `own_mib` and what the other clients hold comes off the card in the row's arithmetic. Without a reading the
        flag is `display_reserve_mib` when a display is connected (the engine then leaves that much free beyond the desktop), as it was before the matrix
        read the card."""
        held = self.others_mib
        if held is not None:
            return own_mib, held
        return (int(self.costs["display_reserve_mib"]) if self.display else own_mib), 0


def gate(code: str, ok: bool, message: str, kind: str = "model", **params) -> dict:
    """kind "model": a fact about the file; kind "resource": a fact about this machine."""
    return {"code": code, "ok": bool(ok), "hard": True, "kind": kind, "params": params, "message": message}


# The gate codes of a llama.cpp engine's architecture gate (`_llama_architecture_gate`): `architecture`, the build does not read the model's
# architecture or does; `architecture_deferred`, the build reads it and defers it to an engine whose build is preferred. Whoever asks what the
# gate said of an engine looks for either.
ARCHITECTURE_GATES = ("architecture", "architecture_deferred")


# The gates of the card's memory. The others of kind "resource" count the RAM, llama.cpp's `memory` with the card.
CARD_GATES = ("vram_fit", "expert_slots", "host_layers")
# From how much on a row that has too little of the card's memory says what other programs hold of it. A desktop that draws on another GPU left 26 to 167 MiB here in the arms of 2026-12-16 to 2026-12-23, one that draws
# on this card 810 to 1,058 since 2026-12-28 (the start of Muse Glimmer 1.5 at 1,048,576 tokens was refused for them).
HELD_SAID_MIB, HOLDERS_SAID = 256, 3


def warning(code: str, message: str, **params) -> dict:
    return {"code": code, "params": params, "message": message}


def _gib(value) -> float | None:
    return None if value is None else round(value / GIB, 2)


def _usable_text(usable) -> str:
    return "an unknown amount of" if usable is None else "%.1f GiB" % (usable / GIB)


def _floor_to(value: float, step: int) -> int:
    return int(value // step * step)


def _context_limited(message: str, wanted, served: int, trained) -> dict:
    """The warning `context_limited` of a row that serves `served` tokens of the `wanted` ones. A context past the model's trained length has that length in its parameters (`trained`), also
    when the card holds less still: it is refused whatever the memory is, where a context that the card as it is now shortens may fit another reading (`overgear.arms.row_findings`)."""
    params = {"requested": wanted, "limit": served}
    if wanted and trained and int(wanted) > trained:
        params["trained"] = trained
        if served < trained:  # the message is about the card
            message += " (on any card the most is the model's trained length, %d tokens)" % trained
    return warning("context_limited", message, **params)


def _row(gates: list, warnings: list, config: dict, estimate, ready: bool, preparation) -> dict:
    supported = all(g["ok"] for g in gates if g["kind"] == "model")
    eligible = all(g["ok"] for g in gates)
    return {"eligible": eligible, "supported": supported,
            "runnable": eligible and ready and preparation is None,
            "gates": gates, "warnings": warnings, "config": config, "estimate": estimate,
            "measured": None}


def _not_built_warning(engine: str, ctx: Context) -> list:
    if ctx.builds.get(engine):
        return []
    broken = (ctx.options.get("engine_problems") or {}).get(engine)
    if broken:  # it is there, and lost a part of what it needs (`App.engine_problems`)
        return [warning("engine_broken", broken["text"], engine=engine, part=broken["part"], names=broken["names"])]
    hint = {"strata": "scripts/build-strata.sh and the Strata venv (docs/multi-engine.md, Preparing Strata)",
            "strata-inkling": "scripts/build-strata.sh and the Strata venv (docs/multi-engine.md, Preparing Strata)",
            "strata-q4": "scripts/build-strata-q4.sh (docs/multi-engine.md, strata-q4)",
            "strata-nemochonk": "scripts/build-strata-nemochonk.sh and the venv of scripts/build-strata-q4.sh (docs/multi-engine.md, strata-nemochonk)",
            "llama-vulkan": "scripts/build-llama.sh", "llama-hip": "scripts/build-llama.sh",
            "llama-next-vulkan": "scripts/build-llama-next.sh", "llama-next-hip": "scripts/build-llama-next.sh",
            "llama-fm-vulkan": "scripts/build-llama-fm.sh", "llama-fm-hip": "scripts/build-llama-fm.sh",
            "comfyui": "scripts/build-comfyui.sh", "sdcpp": "scripts/build-sdcpp.sh"}[engine]
    return [warning("engine_not_built", "%s is not built: %s" % (engine, hint), engine=engine)]


def _hardware_warnings(ctx: Context) -> list:
    out = []
    if ctx.vram_bytes is None:
        out.append(warning("hardware_unknown", "no AMD GPU reading for GPU %d: memory was not checked"
                           % ctx.gpu_index, gpu=ctx.gpu_index))
    if ctx.display:
        reserve = ctx.desktop_reserve_mib()
        held = ctx.others_mib
        out.append(warning("display_on_gpu", "a display is connected to this GPU: %d MiB of VRAM stay reserved for the desktop (%s)"
                           % (reserve, "%d MiB that the card holds now for other programs, and a margin of %d MiB" % (held, ctx.costs["display_margin_mib"])
                              if held is not None else "the card's memory in use cannot be read, so the floor stands"),
                           reserve_mib=reserve, held_mib=held))
    return out


# ---------------------------------------------------------------- Strata

def _strata_model_gates(d: dict) -> list:
    arch = d.get("arch")
    gates = [gate("architecture", arch == "qwen4exp",
                  "qwen4exp (Qwen3.8-Flash-Next)" if arch == "qwen4exp" else
                  "GGUF architecture '%s' is not supported: Strata runs only Qwen3.8-Flash-Next MoE GGUFs "
                  "(architecture 'qwen4exp')" % arch, arch=arch)]
    if arch != "qwen4exp":
        return gates
    params = d["params"]
    problems = []
    for key, want in list(STRATA_GEOMETRY.items()) + [("num_experts", None), ("num_experts_per_tok", None)]:
        name = STRATA_GEOMETRY_KEYS[key]
        if params.get(key) is None:
            problems.append("missing %s" % name)
        elif want is not None and params[key] != want:
            problems.append("%s = %s, expected %s" % (name, params[key], want))
    gates.append(gate("model_geometry", not problems, "; ".join(problems) or "48 layers, 2560 wide, 24/2 heads",
                      problems=problems))
    tensor_problems = d.get("strata", {}).get("tensor_problems", [])
    gates.append(gate("tensor_set", not tensor_problems,
                      "every expert, router, embedding and head tensor is present" if not tensor_problems else
                      "qwen4exp metadata, but %s: not a Strata-compatible Qwen3.8-Flash-Next file"
                      % "; ".join(tensor_problems[:3]), problems=tensor_problems))
    gates.append(_strata_quant_gate(d))
    return gates


def _block_elements(type_name: str) -> int:
    return gguf.GGML_TYPES.get(gguf.TYPE_IDS.get(type_name, -1), (None, 0, 0))[1] or 0


def _strata_layer_problem(gate_up, down, hidden, n_ff):
    """Why one layer's experts cannot run, following native_expert_supported (iq_kernels.cu)."""
    if gate_up is None or down is None:
        return None  # a missing tensor; the tensor_set gate reports it
    if "/" in gate_up:
        return "gate and up differ in type (%s), which tools/iq_pack.py refuses" % gate_up
    if gate_up not in STRATA_GATE_UP or down not in STRATA_DOWN:
        return "experts are %s/%s, which Strata has no GPU kernels for" % (gate_up, down)
    if hidden and n_ff and (hidden % 256 or hidden % _block_elements(gate_up) or n_ff % _block_elements(down)):
        return "experts are %s/%s, whose blocks do not divide %s x %s" % (gate_up, down, hidden, n_ff)
    return None


def _strata_quant_gate(d: dict) -> dict:
    hidden, n_ff = d["params"].get("hidden_size"), d["params"].get("moe_intermediate_size")
    for layer, (gate_up, down) in enumerate(d.get("experts_by_layer") or []):
        problem = _strata_layer_problem(gate_up, down, hidden, n_ff)
        if problem:
            return gate("expert_quant", False, "layer %d's %s" % (layer, problem), layer=layer,
                        gate_up=gate_up, down=down)
    return gate("expert_quant", True, "expert types %s / %s have GPU kernels"
                % ("+".join(d["quant"]["expert_gate_up"]), "+".join(d["quant"]["expert_down"])),
                gate_up=d["quant"]["expert_gate_up"], down=d["quant"]["expert_down"])


def strata_budget_gib(ram_available_bytes, costs: dict, left_gib=None):
    """Suggested --resident-budget-gib: floor(MemAvailable - left), at least 8 GiB; left is strata_ram_left_gib
    (24) unless given."""
    if ram_available_bytes is None:
        return None
    left = costs["strata_ram_left_gib"] if left_gib is None else left_gib
    budget = int(math.floor(ram_available_bytes / GIB - left))
    return max(costs["strata_min_budget_gib"], budget)


def _strata_mtp_layer(ctx: Context) -> bool:
    """Whether the engine loads the MTP layer, whose K/V and indexer rows grow with the context. DFlash2 replaces it
    (strata_drafter, the adapter's chosen drafter) with a ring of a fixed 2048 rows."""
    return bool(ctx.options.get("strata_mtp_ready")) and ctx.options.get("strata_drafter") != "dflash2"


def _strata_memory(d: dict, ctx: Context) -> dict:
    p, c = d["params"], ctx.costs
    kv = ctx.options.get("strata_kv") or "int8"
    attention = (p.get("layers") or 0) // STRATA_QSA_INTERVAL
    mtp = _strata_mtp_layer(ctx)
    drafter = STRATA_KV_CELL_BYTES["int8" if kv == "k8v4" else kv] if mtp else 0
    resident = int(c["strata_kv_resident_cells"])
    reserve_mib, others_mib = ctx.strata_reserve(int(c["strata_engine_reserve_mib"]))
    usable = None if ctx.vram_bytes is None else ctx.vram_bytes - (reserve_mib + others_mib + c["vram_runtime_reserve_mib"]) * MIB
    dense = d["bytes"]["weights"] - d["bytes"]["experts"] - d["bytes"]["host_only"]
    index = attention * STRATA_INDEX_CELL_BYTES + STRATA_TOKEN_BYTES
    return {"kv": kv, "kv_per_token": attention * STRATA_KV_CELL_BYTES[kv] + drafter,
            # the drafter's indexer rows go with its K/V; streamed, it keeps only its page table byte in VRAM
            "index_per_token": index + mtp * STRATA_INDEX_CELL_BYTES, "index_streamed_per_token": index + mtp,
            "kv_resident_cells": max(resident, STRATA_KV_RESIDENT_MIN) if resident > 0 else 0,
            "reserve_mib": reserve_mib, "usable": usable, "dense": dense,
            "fixed": dense + c["strata_workspace_mib"] * MIB,
            "budget_gib": strata_budget_gib(ctx.ram_available_bytes, c), "ram_left_gib": c["strata_ram_left_gib"]}


def _strata_kv_bytes(memory: dict, context: int) -> tuple:
    """(VRAM, pinned RAM) of the K/V cache and its index at `context` tokens. KV streaming (--kv-resident N, a
    context past N cells) pins the K/V in RAM and keeps N cells per layer of it in VRAM; the index stays there."""
    kv, cells = memory["kv_per_token"], memory["kv_resident_cells"]
    if cells and context > cells:
        return memory["index_streamed_per_token"] * context + kv * cells, kv * context
    return (kv + memory["index_per_token"]) * context, 0


def _suggest_strata_context(memory: dict, costs: dict, limit=None) -> int:
    cap = min(costs["context_cap_tokens"], limit or costs["context_cap_tokens"])
    if memory["usable"] is None:
        return int(cap)
    streamed = memory["kv_resident_cells"]
    per_token = memory["index_streamed_per_token"] if streamed else memory["index_per_token"] + memory["kv_per_token"]
    room = (memory["usable"] - memory["fixed"] - memory["kv_per_token"] * streamed) * costs["strata_kv_vram_share"]
    return max(int(costs["min_context_tokens"]), min(int(cap), _floor_to(room / per_token, 1024)))


def _strata_budget(memory: dict, ctx: Context, context: int):
    """--resident-budget-gib at `context` tokens: MemAvailable less the RAM kept for the system and less the RAM a
    streamed K/V pins (the engine pins it before it copies experts)."""
    ram = ctx.ram_available_bytes
    return strata_budget_gib(None if ram is None else ram - _strata_kv_bytes(memory, context)[1], ctx.costs,
                             memory["ram_left_gib"])


def _strata_residency(d: dict, memory: dict, context: int) -> dict:
    """Fractions of expert bytes held in VRAM, RAM and on disk (uniform routing assumed). The RAM budget
    holds experts the VRAM cache does not: the engine copies the ones ranked after the cache's."""
    experts = d["bytes"]["experts"] or 1
    cache = 0.0 if memory["usable"] is None else \
        max(0.0, memory["usable"] - memory["fixed"] - _strata_kv_bytes(memory, context)[0])
    vram = min(1.0, cache / experts)
    ram = 1.0 - vram if memory["budget_gib"] is None else min(1.0 - vram, memory["budget_gib"] * GIB / experts)
    return {"vram": vram, "ram": ram, "ssd": max(0.0, 1.0 - vram - ram)}


def _strata_estimate(d: dict, ctx: Context, memory: dict, context: int, where: dict) -> dict:
    p, b, c = d["params"], d["bytes"], ctx.costs
    share = p["num_experts_per_tok"] / p["num_experts"] if p.get("num_experts") else 0.0
    vram_rate = c["vram_bandwidth_gbs"] * 1e9 * c["strata_decode_efficiency"]
    expert_seconds_per_byte = (where["vram"] / vram_rate + where["ram"] / (c["host_expert_bandwidth_gbs"] * 1e9)
                               + where["ssd"] / (c["ssd_bandwidth_gbs"] * 1e9))
    dense_read = memory["dense"] + memory["kv_per_token"] * c["estimate_context_tokens"]
    seconds = dense_read / vram_rate + b["experts"] * share * expert_seconds_per_byte
    active_params = b["weights_elements"] - b["expert_elements"] + b["expert_elements"] * share
    compute = c["gpu_compute_tflops"] * 1e12 * c["strata_prefill_efficiency"]
    # the host-only table counts in RAM only beside a copy of every expert the VRAM cache does not hold: the rule of the
    # fork's `--ple-io cached`. Upstream's engine, which no longer gets that flag, decides `--ple-io` itself and may read
    # the rows from the SSD (not measured: the estimate is optimistic about RAM there)
    vram_kv, ram_kv = _strata_kv_bytes(memory, context)
    ram_bytes = b["experts"] * where["ram"] + (b["host_only"] if where["ssd"] == 0 else 0) + ram_kv
    vram = memory["usable"] if memory["usable"] is not None else memory["fixed"] + vram_kv
    return {"decode_tok_s": round(1.0 / seconds, 1) if seconds > 0 else None,
            "prefill_tok_s": round(compute / (2 * active_params), 0) if active_params else None,
            "memory": {"vram_gib": _gib(vram), "ram_gib": _gib(ram_bytes)}, "basis": "estimate",
            "residency": {k: round(v, 3) for k, v in where.items()},
            "assumptions": ["dense weights and KV from VRAM at %.0f%% of %.0f GB/s"
                            % (100 * c["strata_decode_efficiency"], c["vram_bandwidth_gbs"]),
                            "routed experts hit VRAM/RAM/SSD in proportion to the bytes each holds (uniform "
                            "routing; the expert profile ranks hot experts first, so this is conservative)",
                            "RAM-resident experts at %g GB/s, SSD at %g GB/s"
                            % (c["host_expert_bandwidth_gbs"], c["ssd_bandwidth_gbs"]),
                            "no speculative (MTP) decoding gain counted"]}


def _strata_preparation(d: dict, ctx: Context):
    facts = d.get("strata", {})
    if facts.get("pack_problem"):
        return facts["pack_problem"]
    if facts.get("pack_experts") not in (None, d["params"].get("num_experts")):
        return "the pack holds %s experts per layer, the GGUF %s" % (facts["pack_experts"],
                                                                      d["params"].get("num_experts"))
    return None


def _strata_resource_gates(d: dict, ctx: Context, memory: dict) -> list:
    c = ctx.costs
    need = memory["fixed"] + _strata_kv_bytes(memory, c["min_context_tokens"])[0]
    fits = memory["usable"] is None or need <= memory["usable"]
    ram = ctx.ram_available_bytes
    minimum = (c["strata_min_budget_gib"] + c["strata_resident_headroom_gib"]) * GIB
    return [gate("vram_fit", fits, "dense weights, scratch and a %d-token KV cache need %.1f GiB of %s usable VRAM"
                 % (c["min_context_tokens"], need / GIB, _usable_text(memory["usable"])), kind="resource",
                 need_gib=_gib(need), usable_gib=_gib(memory["usable"])),
            gate("ram_budget", ram is None or ram >= minimum,
                 "%s GiB RAM available; Strata needs at least %d GiB (its smallest expert budget plus headroom)"
                 % (_gib(ram), minimum // GIB), kind="resource", available_gib=_gib(ram),
                 minimum_gib=minimum // GIB)]


def _strata_warnings(d: dict, ctx: Context, memory: dict, preparation, where: dict, context: int) -> list:
    out = _hardware_warnings(ctx) + _not_built_warning("strata", ctx)
    p, facts = d["params"], d.get("strata", {})
    trained = p.get("max_position_embeddings")
    if trained and context > trained:
        out.append(warning("context_extended", "the %d-token context is longer than the %d tokens the model was "
                           "trained on: Strata extends it with YaRN, factor %g, which changes every position "
                           "(experimental)" % (context, trained, context / trained),
                           context=context, trained=trained, factor=context / trained))
    if p.get("num_experts") not in STRATA_TESTED_EXPERTS or p.get("num_experts_per_tok") != 10:
        out.append(warning("untested_expert_shape", "%s experts, top-%s: Strata was run with 512 (Flash-Next) "
                           "or 256 (Coder) experts, top-10" % (p.get("num_experts"), p.get("num_experts_per_tok")),
                           experts=p.get("num_experts"), top_k=p.get("num_experts_per_tok")))
    fingerprint = facts.get("fingerprint") or {}
    if fingerprint.get("kind") in ("layout", "untested"):
        out.append(warning("untested_file", fingerprint["message"], kind=fingerprint["kind"]))
    if preparation:
        out.append(warning("strata_pack_missing", "%s. Make it with: python tools/iq_pack.py --gguf %s --out "
                           "<pack> --compat-bf16 (engines/strata, venv-strata)" % (preparation, d["path"]),
                           problem=preparation))
    if not ctx.options.get("strata_mtp_ready") and ctx.options.get("strata_drafter") != "dflash2":
        out.append(warning("strata_mtp_missing", "no MTP drafter (mtp/rt): Strata drafts from prompt lookup only"))
    budget = memory["budget_gib"]
    if where["ssd"] > 0:
        out.append(warning("ssd_streaming", "experts (%.1f GiB) exceed the VRAM cache and the %d GiB RAM budget: "
                           "the rest is read from disk on demand, which is slow" % (d["bytes"]["experts"] / GIB, budget),
                           experts_gib=_gib(d["bytes"]["experts"]), budget_gib=budget))
    left, smallest = memory["ram_left_gib"], ctx.costs["strata_min_budget_gib"]
    if ctx.ram_available_bytes is not None and ctx.ram_available_bytes / GIB - left < smallest:
        out.append(warning("ram_budget_floor", "less than %d GiB RAM would stay free for the system with the "
                           "smallest %d GiB budget" % (left, smallest)))
    return out


def evaluate_strata(d: dict, ctx: Context) -> dict:
    gates = _strata_model_gates(d)
    if not all(g["ok"] for g in gates):
        return _row(gates, [], {}, None, ctx.builds.get("strata", False), None)
    memory = _strata_memory(d, ctx)
    gates += _strata_resource_gates(d, ctx, memory)
    preparation = _strata_preparation(d, ctx)
    c = ctx.costs
    context = _suggest_strata_context(memory, c)
    memory["budget_gib"] = _strata_budget(memory, ctx, context)
    where = _strata_residency(d, memory, context)
    trained = d["params"].get("max_position_embeddings")
    if trained and context > trained and where["ssd"] > 0:
        # past the trained length only while every expert stays in the VRAM cache or the RAM budget
        context = _suggest_strata_context(memory, c, trained)
        memory["budget_gib"] = _strata_budget(memory, ctx, context)
        where = _strata_residency(d, memory, context)
    spill = where["ssd"] > 0
    if spill:
        # Experts that neither the VRAM cache nor the RAM budget holds are read from the GGUF files whenever a token or
        # a prompt routes to them, and the disk sets the speed. Read them around the OS file cache: on a 60 GiB machine
        # its read-ahead read up to 2.7x the bytes and an 8k-token prompt outlasted the server's watchdog. With no file
        # cache to feed, the RAM it kept goes to the budget, and the VRAM of a very long KV cache to experts: 32 GiB
        # and 262144 tokens decoded new prompts at 3 to 6 tok/s, 44 GiB at 8 to 14, 48 GiB at 13 to 19 (amd-rdna3.md).
        memory["ram_left_gib"] = c["strata_spill_ram_left_gib"]
        context = min(context, max(int(c["min_context_tokens"]), int(c["strata_spill_context_tokens"])))
        memory["budget_gib"] = _strata_budget(memory, ctx, context)
        where = _strata_residency(d, memory, context)
    config = {"max_context": context, "kv": memory["kv"],
              "kv_resident": memory["kv_resident_cells"] if 0 < memory["kv_resident_cells"] < context else None,
              "resident_budget_gib": memory["budget_gib"], "vram_reserve_mib": memory["reserve_mib"],
              "expert_cache": "auto", "prefill": "auto", "file_tier": "direct" if spill else "auto",
              "spec": 4 if _strata_mtp_layer(ctx) else None, "gpu": ctx.gpu_index,
              # a spill gives every GiB it can to the experts on the disk
              "conversation_cache_mib": 0 if spill else int(c["strata_conversation_cache_mib"])}
    return _row(gates, _strata_warnings(d, ctx, memory, preparation, where, context), config,
                _strata_estimate(d, ctx, memory, context, where), ctx.builds.get("strata", False), preparation)


# ---------------------------------------------------------------- strata-inkling

def evaluate_inkling(d: dict, ctx: Context) -> dict:
    """Inkling-2-Mini on upstream Strata's strata-inkling (docs/multi-engine.md, "strata-inkling"). The engine reads the
    GGUF as it is and places the experts by itself: those that do not fit the VRAM stay in RAM."""
    built = ctx.builds.get("strata-inkling", False)
    arch = d.get("arch")
    gates = [gate("architecture", arch in INKLING_ARCHES,
                  "%s (Inkling-2-Mini)" % arch if arch in INKLING_ARCHES else
                  "GGUF architecture '%s' is not supported: strata-inkling runs only Inkling-2-Mini GGUFs (architecture "
                  "'inkling2_loop' or 'inkling2')" % arch, arch=arch)]
    if arch not in INKLING_ARCHES:
        return _row(gates, [], {}, None, built, None)
    gates.append(_language_model_gate(d))
    c, p = ctx.costs, d["params"]
    weights = d["bytes"]["weights"]
    usable = None if ctx.vram_bytes is None else ctx.vram_bytes - (
        c["vram_runtime_reserve_mib"] + c["inkling_workspace_mib"] + ctx.desktop_reserve_mib()) * MIB
    ram = ctx.ram_available_bytes
    room = None if ram is None else ram - c["inkling_ram_left_gib"] * GIB
    gates.append(gate("memory", usable is None or room is None or weights <= usable + room,
                      "%.1f GiB of weights for %s of VRAM and %s of RAM" % (weights / GIB, _usable_text(usable),
                                                                           _usable_text(room)),
                      "resource", weights_gib=_gib(weights), vram_gib=_gib(usable), ram_gib=_gib(room)))
    warnings = _hardware_warnings(ctx) + _not_built_warning("strata-inkling", ctx)
    host = 0 if usable is None else max(0, weights - usable)
    if host:
        warnings.append(warning("experts_in_ram", "%.1f GiB of the weights do not fit the VRAM and stay in host RAM: "
                                "slower than the estimate, which is for a model whole in VRAM" % (host / GIB),
                                host_gib=_gib(host)))
    drafting = ctx.options.get("inkling_drafting") or "off"
    drafter_file = ctx.options.get("inkling_drafter_file")
    if drafting == "dflash2" and not drafter_file:
        warnings.append(warning("no_drafter", "no dflash2.safetensors (the DFlash 2 drafter) sits beside the model: "
                                "strata-inkling starts with --draft off, without speculative decoding"))
    context = int(min(p.get("max_position_embeddings") or c["inkling_context_tokens"], c["inkling_context_tokens"]))
    config = {"max_context": context, "drafter": "dflash2" if drafting == "dflash2" and drafter_file else "off",
              "gpu": ctx.gpu_index}
    vram = weights if usable is None else min(weights, max(0, usable))
    estimate = {"decode_tok_s": c["inkling_decode_tok_s"], "prefill_tok_s": c["inkling_prefill_tok_s"],
                "memory": {"vram_gib": _gib(vram), "ram_gib": _gib(weights - vram)}, "basis": "estimate",
                "assumptions": ["measured on the RX 7900 XTX (UD-Q4_K_XL, whole in VRAM, 2026-11-24) and the same for "
                                "every build and machine: %g tok/s decode, %g tok/s prefill at 2K tokens"
                                % (c["inkling_decode_tok_s"], c["inkling_prefill_tok_s"]),
                                "with the DFlash 2 drafter, on the quick suite's prose prompt (code about 1.5 times faster)"]}
    return _row(gates, warnings, config, estimate, built, None)


# ---------------------------------------------------------------- strata-q4

def _block_geometry(type_name: str) -> tuple:
    """(elements, bytes) of one block of a ggml type, (0, 0) when unknown here."""
    _, elements, size = gguf.GGML_TYPES.get(gguf.TYPE_IDS.get(type_name, -1), (None, 0, 0))
    return elements or 0, size or 0


def _q4_expert_bytes(gate_up, down, hidden: int, ff: int) -> int:
    """Bytes of one expert (gate, up and down matrices) in these ggml types, 0 when a type is unknown: the engine's cache slot."""
    gu_elements, gu_size = _block_geometry(gate_up or "")
    d_elements, d_size = _block_geometry(down or "")
    if not (gu_elements and d_elements):
        return 0
    return 2 * ff * hidden // gu_elements * gu_size + hidden * ff // d_elements * d_size


def _q4_experts(d: dict) -> tuple:
    """(bytes of the trunk's experts, how many experts there are) of the 40 layers the engine's cache holds; the MTP block's are not
    in it (they are loaded with the MTP layer)."""
    p = d["params"]
    trunk, hidden, ff, count = (p["trunk_layers"], p["hidden_size"], p["moe_intermediate_size"], p["num_experts"])
    layers = (d.get("experts_by_layer") or [])[:trunk]
    return sum(count * _q4_expert_bytes(gate_up, down, hidden, ff) for gate_up, down in layers), trunk * count


def _q4_quant_gate(d: dict) -> dict:
    trunk = d["params"]["trunk_layers"]
    for layer, (gate_up, down) in enumerate((d.get("experts_by_layer") or [])[:trunk]):
        if gate_up is None or down is None:
            return gate("q4_expert_quant", False, "layer %d has no gate, up or down experts" % layer, layer=layer)
        if "/" in gate_up:
            return gate("q4_expert_quant", False, "layer %d: gate and up differ in type (%s), which tools/iq_pack.py refuses"
                        % (layer, gate_up), layer=layer, gate_up=gate_up, down=down)
        if gate_up not in q4engine.EXPERT_GATE_UP or down not in q4engine.EXPERT_DOWN:
            return gate("q4_expert_quant", False, "layer %d's experts are %s/%s, which the compiled expert kernels do not read"
                        % (layer, gate_up, down), layer=layer, gate_up=gate_up, down=down)
    return gate("q4_expert_quant", True, "expert types %s / %s have GPU kernels"
                % ("+".join(sorted({gu for gu, _ in (d.get("experts_by_layer") or [])[:trunk]})),
                   "+".join(sorted({dn for _, dn in (d.get("experts_by_layer") or [])[:trunk]}))))


def _q4_model_gates(d: dict) -> list:
    arch = d.get("arch")
    gates = [gate("architecture", arch == "qwen4exp",
                  "qwen4exp (Qwen4-35B-A3B)" if arch == "qwen4exp" else
                  "GGUF architecture '%s' is not supported: strata-q4 runs only Qwen4-35B-A3B GGUFs (architecture 'qwen4exp' "
                  "with the geometry of q4_lite)" % arch, arch=arch)]
    if arch != "qwen4exp":
        return gates
    problems = q4engine.geometry_problems(d)
    gates.append(gate("q4_geometry", not problems, "; ".join(problems) or
                      "40 layers and an MTP block, 2048 wide, 16/2 heads, 256 experts top-8 of width 512", problems=problems))
    tensor_problems = d.get("strata", {}).get("tensor_problems", [])
    gates.append(gate("tensor_set", not tensor_problems,
                      "every expert, router, embedding and head tensor is present" if not tensor_problems else
                      "qwen4exp metadata, but %s: not a Strata-compatible Qwen4-35B-A3B file" % "; ".join(tensor_problems[:3]),
                      problems=tensor_problems))
    if not problems:
        gates.append(_q4_quant_gate(d))
    return gates


def _q4_drafting(ctx: Context) -> dict:
    """The drafter of a strata-q4 start: {drafter, spec, problem}. "mtp" (the MTP layer) is the default; "dflash2" only when the start option
    `strata_q4_drafter` asks for it and its pack is made (`strata_q4_dflash2`, looked for by the adapter when it is asked for). An asked-for
    drafter that cannot run leaves the default in the row and the reason in `problem`: App.start_engine refuses such a start (`bad_options`)
    instead of starting with another drafter."""
    o, problem, drafter = ctx.options, None, "mtp"
    if o.get("strata_q4_drafter") == "dflash2":
        if o.get("strata_q4_dflash2"):
            drafter = "dflash2"
        else:
            problem = o.get("strata_q4_dflash2_problem") or "no DFlash2 drafter pack is known for this model"
    spec = (o.get("strata_q4_dflash2_spec") or 8) if drafter == "dflash2" else (o.get("strata_q4_spec") or 4)
    return {"drafter": drafter, "spec": spec, "problem": problem}


def _q4_memory(d: dict, ctx: Context) -> dict:
    """What the engine keeps where, before the context is chosen. The expert cache takes the VRAM that is left (generate.cpp, "expert
    cache auto"): the card less the file's dense weights, the engine's working memory and the context's K/V cells and index, less
    the reserve, the draft head's rows and what the engine allocates after the cache; the experts that do not fit are held in RAM."""
    p, c, o = d["params"], ctx.costs, ctx.options
    kv = o.get("strata_q4_kv") or "q4_0"
    attention = p["trunk_layers"] // STRATA_QSA_INTERVAL
    resident = o.get("strata_q4_kv_resident", 32768) or 0
    vocab = mtp_draft_vocab(d)
    experts, slots = _q4_experts(d)
    reserve_mib, others_mib = ctx.strata_reserve(int(c["strata_q4_vram_reserve_mib"]))
    index = attention * STRATA_INDEX_CELL_BYTES + STRATA_TOKEN_BYTES
    dense = d["bytes"]["weights"] - d["bytes"]["experts"] - d["bytes"]["host_only"]
    drafting = _q4_drafting(ctx)
    return {"kv": kv, "kv_per_token": attention * STRATA_KV_CELL_BYTES[kv], "index_per_token": index,
            "index_streamed_per_token": index, "kv_resident_cells": max(resident, STRATA_KV_RESIDENT_MIN) if resident > 0 else 0,
            "dense": dense, "reserve_mib": reserve_mib, "others_mib": others_mib, "experts": experts, "slots": slots,
            "slot_bytes": experts / slots if slots else 0,
            "workspace_mib": c["strata_q4_workspace_dflash2_mib" if drafting["drafter"] == "dflash2" else "strata_q4_workspace_mib"],
            # the rows of the LM head the MTP layer drafts among, and what the engine allocates after the cache
            "head": (vocab["bytes"] if vocab else 0) + c["strata_q4_after_cache_mib"] * MIB,
            "spec": drafting["spec"], "drafting": drafting}


def _q4_cache_room(memory: dict, ctx: Context, context: int):
    """VRAM bytes the expert cache can take at `context` tokens, negative when even the dense part does not fit; None without a reading."""
    if ctx.vram_bytes is None:
        return None
    fixed = memory["dense"] + memory["workspace_mib"] * MIB + (memory["reserve_mib"] + memory["others_mib"]) * MIB + memory["head"]
    return ctx.vram_bytes - fixed - _strata_kv_bytes(memory, context)[0]


def _q4_context(memory: dict, ctx: Context, limit: int, requested) -> int:
    """The context: `requested` or `strata_q4_context_tokens`, never past the trained length (no scaling of the rotary angles is measured
    here), and not more than the card holds beside the dense part: the K/V cells and the index rows come first, the cache of experts
    gets what is left."""
    c = ctx.costs
    context = min(int(requested or c["strata_q4_context_tokens"]), limit)
    floor = int(c["min_context_tokens"])
    while context > floor and (_q4_cache_room(memory, ctx, context) or 0) < 0:
        context = max(floor, _floor_to(context * 0.9, 1024))
    return context


def _q4_resident_ram(d: dict, c: dict, memory: dict, pinned: float, cached: int) -> dict:
    """The anonymous RAM (bytes) of the engine's resident RAM mode, by what holds it, and the sum of what it holds at ready: the experts the
    VRAM cache does not hold plus the slots the prompt path lends, held once and page-locked; the PLE table, read into anonymous memory (a
    file-mapped table was page cache that other reads evicted: 43 % of it within one start); the K/V pinned by streaming; the engine's other
    memory. The conversation cache is listed beside them and not in the sum: it fills as conversations are parked, no measured run filled it, and
    the margin the thresholds were read from (strata_q4_ram_left_gib) is the one the runs left without it; a full cache takes its size from that margin."""
    slots = memory["slots"]
    parts = {"experts": min(slots, slots - cached + int(c["strata_q4_resident_lent_slots"])) * memory["slot_bytes"],
             "ple_table": d["bytes"]["host_only"], "kv_pinned": pinned, "engine": c["strata_q4_resident_other_gib"] * GIB}
    return {**parts, "total": sum(parts.values()), "conversation_cache": c["strata_q4_conversation_cache_mib"] * MIB}


def _q4_estimate(d: dict, ctx: Context, memory: dict, context: int) -> dict:
    c = ctx.costs
    room = _q4_cache_room(memory, ctx, context)
    total, slots = memory["experts"], memory["slots"]
    cached = slots if room is None else min(slots, max(0, int(room // memory["slot_bytes"]))) if memory["slot_bytes"] else 0
    in_vram = cached / slots if slots else 0.0
    vram_kv, pinned = _strata_kv_bytes(memory, context)
    resident = cached < slots  # the experts the cache does not hold are held in RAM: the resident RAM mode
    ram = _q4_resident_ram(d, c, memory, pinned, cached) if resident else None
    seconds = 1.0 / c["strata_q4_decode_tok_s"] + c["strata_q4_miss_ms"] / 1000.0 * (1.0 - in_vram)
    vram = None if room is None else ctx.vram_bytes - max(0, room - cached * memory["slot_bytes"])
    assumptions = ["%g tok/s with every expert in the VRAM cache (Qwen4-35B-A3B UD-Q3_K_XL, the quick prompt, 524288 tokens, measured "
                   "2026-12-04), plus %g ms a token for the whole share of experts the cache does not hold (the line through UD-Q8_K_XL's "
                   "116 tok/s at 48 %% in VRAM, measured before the resident RAM mode, which ran Italian prose 22 to 28 %% faster than "
                   "that start: the estimate is below it)" % (c["strata_q4_decode_tok_s"], c["strata_q4_miss_ms"]),
                   "prompt reading is not estimated (not measured on this engine)"]
    if resident:
        assumptions.insert(1, "the experts the cache does not hold stay in RAM (%.1f GiB), with the PLE table (%.1f GiB), the pinned K/V and "
                              "the engine's other memory: %.1f GiB of anonymous RAM at ready, and up to %d MiB more when the conversation "
                              "cache is full" % (ram["experts"] / GIB, ram["ple_table"] / GIB, ram["total"] / GIB,
                                                 c["strata_q4_conversation_cache_mib"]))
    return {"decode_tok_s": round(1.0 / seconds, 1), "prefill_tok_s": None,
            "memory": {"vram_gib": _gib(vram), "ram_gib": _gib(ram["total"] if ram else pinned)}, "basis": "estimate",
            "residency": {"vram": round(in_vram, 3), "ram": round(1.0 - in_vram, 3), "ssd": 0.0},
            "cache_slots": [cached, slots], "assumptions": assumptions, "resident_ram": ram}


def evaluate_strata_q4(d: dict, ctx: Context) -> dict:
    """Qwen4-35B-A3B on upstream Strata's q4_lite build (docs/multi-engine.md, "strata-q4"). The engine reads the file the
    scripts/strata-q4-prep.sh made beside the model, keeps the dense part and as many experts as fit in VRAM and holds the others in
    RAM, once, with the PLE table (the resident RAM mode); a start that would leave too little RAM is not eligible."""
    built = ctx.builds.get("strata-q4", False)
    gates = _q4_model_gates(d)
    if not all(g["ok"] for g in gates):
        return _row(gates, [], {}, None, built, None)
    c, p = ctx.costs, d["params"]
    memory = _q4_memory(d, ctx)
    floor = _q4_cache_room(memory, ctx, int(c["min_context_tokens"]))
    need = None if floor is None else ctx.vram_bytes - floor
    gates.append(gate("vram_fit", floor is None or floor >= 0,
                      "the dense weights (%.1f GiB), the engine's working memory, the reserve and a %d-token K/V cache need %s of "
                      "%s of VRAM" % (memory["dense"] / GIB, c["min_context_tokens"], _usable_text(need),
                                      _usable_text(ctx.vram_bytes)), kind="resource", need_gib=_gib(need),
                      vram_gib=_gib(ctx.vram_bytes)))
    preparation = ctx.options.get("strata_q4_problem")
    requested = ctx.options.get("max_context")
    trained = p.get("max_position_embeddings") or int(c["strata_q4_context_tokens"])
    context = _q4_context(memory, ctx, trained, requested)
    estimate = _q4_estimate(d, ctx, memory, context)
    ram = estimate.pop("resident_ram")
    cells = memory["kv_resident_cells"]
    drafting = memory["drafting"]
    config = {"max_context": context, "kv": memory["kv"], "kv_resident": cells if 0 < cells < context else None,
              "vram_reserve_mib": memory["reserve_mib"], "expert_cache": "auto", "prefill": q4engine.PREFILL,
              "spec": memory["spec"], "gpu": ctx.gpu_index, "drafter": drafting["drafter"],
              "resident_experts": True if ram else None,
              "conversation_cache_mib": int(c["strata_q4_conversation_cache_mib"]) if ram else None}
    warnings = _hardware_warnings(ctx) + _not_built_warning("strata-q4", ctx)
    if preparation:
        warnings.append(warning("strata_q4_not_prepared", preparation, problem=preparation))
    if drafting["problem"]:
        warnings.append(warning("drafter_unavailable", "drafter %s cannot run: %s" % (ctx.options["strata_q4_drafter"], drafting["problem"]),
                                drafter=ctx.options["strata_q4_drafter"]))
    if ram:
        gates.append(_q4_ram_gate(ram, ctx, context))
        left = None if ctx.ram_available_bytes is None else ctx.ram_available_bytes - ram["total"]
        if left is not None and c["strata_q4_ram_floor_gib"] * GIB <= left < c["strata_q4_ram_left_gib"] * GIB:
            warnings.append(warning("strata_q4_ram_tight", "the resident RAM mode leaves %.1f GiB of RAM free, under the %g GiB the lab runs "
                                    "needed: the system swaps at the margin, and a start that begins beside other large programs can "
                                    "burst into swap. Close them, or start with a shorter context (each 100,000 tokens pin "
                                    "%.2f GiB of K/V)" % (left / GIB, c["strata_q4_ram_left_gib"],
                                                          memory["kv_per_token"] * 100000 / GIB),
                                    left_gib=_gib(left), wanted_gib=c["strata_q4_ram_left_gib"]))
    asked = int(requested or c["strata_q4_context_tokens"])
    if context < asked:
        warnings.append(_context_limited("%d tokens are wanted and %d is the most strata-q4 serves here: %s"
                                         % (asked, context, "the model's trained length, which is not scaled past" if context == trained
                                            else "the K/V cells and the index of a longer context leave no VRAM for the dense part"), asked, context, trained))
    return _row(gates, warnings, config, estimate, built, preparation)


def _q4_ram_gate(ram: dict, ctx: Context, context: int) -> dict:
    """The resident RAM mode holds its experts, the PLE table and the pinned K/V in RAM: the RAM available must leave `strata_q4_ram_floor_gib`
    beyond them, or the start would swap the engine's own memory (the engine's memory guard stops at 2560 MiB)."""
    c, available = ctx.costs, ctx.ram_available_bytes
    left = None if available is None else available - ram["total"]
    held = ("%.1f GiB of experts the VRAM cache does not hold, %.1f GiB of PLE table, %.1f GiB of K/V pinned at %d tokens and %.1f GiB of the "
            "engine's other memory" % (ram["experts"] / GIB, ram["ple_table"] / GIB, ram["kv_pinned"] / GIB, context, ram["engine"] / GIB))
    return gate("q4_ram_fit", left is None or left >= c["strata_q4_ram_floor_gib"] * GIB,
                "the resident RAM mode holds %.1f GiB in RAM (%s) and %s is available, leaving %s (a full conversation cache of %d MiB takes "
                "that much of it): at least %g GiB must be left"
                % (ram["total"] / GIB, held, _usable_text(available), "an unknown amount" if left is None else "%.1f GiB" % (left / GIB),
                   c["strata_q4_conversation_cache_mib"], c["strata_q4_ram_floor_gib"]), kind="resource", need_gib=_gib(ram["total"]),
                left_gib=_gib(left), available_gib=_gib(available))


# ---------------------------------------------------------------- strata-nemochonk

NEMOCHONK = "nemochonk"
# The GGUF tensor types the engine's loader maps (nc_gguf.hpp:62-86, nc_qtype_from_gguf: any other id is "unsupported GGUF dtype") and, of them, the ones its
# expert loader takes beside the MXFP4 pair (nc_gguf.hpp:200-210, nc_qtype_is_kquant; engine/src/nemochonk/nc_engine.cu:1859-1881: an expert pair is MXFP4 and
# MXFP4, or two of these).
NC_READ_TYPES = frozenset(("F32", "F16", "BF16", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "IQ2_XXS", "IQ2_XS", "IQ3_XXS",
                           "IQ1_S", "IQ4_NL", "IQ3_S", "IQ2_S", "IQ4_XS", "IQ1_M", "MXFP4"))
NC_KQUANT_EXPERTS = frozenset(NC_READ_TYPES - {"F32", "F16", "BF16", "MXFP4"})
NC_KV_TYPES = ("bf16", "q8_0", "q4_0")  # --kv (nc_main.cpp:784-794)
NC_IDX_TILE = 32  # rows of the indexer's score buffer: min(chunk, 32) x context x 4 bytes (nc_engine.cu:280, 3519)
# The prefill chunks at which the engine with patch 0005 was started and its log gave the buffers (strata_nemochonk_chunk_kib_per_token): the row warns at any other.
NC_MEASURED_CHUNKS = (1024, 2048)


def _nc_kv_row_bytes(head_dim: int, kv: str) -> int:
    """Bytes of one K or V row of an attention layer (nc_kernels.cuh:219 nc_kv_row_bytes)."""
    return {"bf16": head_dim * 2, "q8_0": head_dim // 32 * 34, "q4_0": head_dim // 32 * 18}[kv]


def _nc_model_gates(d: dict) -> list:
    arch = d.get("arch")
    gates = [gate("architecture", arch == NEMOCHONK,
                  "nemochonk (Mistral 5 Nano)" if arch == NEMOCHONK else
                  "GGUF architecture '%s' is not supported: strata-nemochonk runs only nemochonk GGUFs (Mistral 5)" % arch, arch=arch)]
    if arch != NEMOCHONK:
        return gates
    p = d["params"]
    heads, problems = p.get("kv_heads_by_layer"), []
    if not heads or len(heads) != p.get("layers"):
        problems.append("nemochonk.attention.head_count_kv is not an array with one entry for each of the %s blocks" % p.get("layers"))
    if p.get("nextn_predict_layers") not in (None, 0, 1):  # nc_config.hpp:448-452
        problems.append("nemochonk.nextn_predict_layers = %s, the engine reads at most one MTP block" % p.get("nextn_predict_layers"))
    if p.get("ssm_conv_kernel") != 4:  # the recurrent layers' convolution state is 3 columns wide (nc_engine.cu:3655-3660)
        problems.append("nemochonk.ssm.conv_kernel = %s, the engine's recurrent state is made for 4" % p.get("ssm_conv_kernel"))
    if not (p.get("head_dim") and p["head_dim"] % 32 == 0 and p.get("indexer_key_length")):
        problems.append("attention.key_length %s and indexer.key_length %s: the K/V cache is stored in blocks of 32 values, and the indexer is needed"
                        % (p.get("head_dim"), p.get("indexer_key_length")))
    if d.get("output_tied"):
        problems.append("the file has no output.weight: the engine reads the output matrix, it does not take the embeddings for it (nc_engine.cu:3720)")
    gates.append(gate("nemochonk_geometry", not problems, "; ".join(problems) or
                      "%d blocks (%d attention, %d recurrent), %d experts top-%s%s" % (
                          p["layers"], sum(1 for h in heads[:p["trunk_layers"]] if h), sum(1 for h in heads[:p["trunk_layers"]] if not h),
                          p["num_experts"] or 0, p["num_experts_per_tok"], ", an MTP block" if d.get("mtp") else ""), problems=problems))
    if problems:
        return gates
    unread = sorted(set(d["quant"]["formats"]) - NC_READ_TYPES)
    mixed = [block for block, (up, down) in enumerate(d["experts_by_layer"])
             if (up or down) and not ((up == down == "MXFP4") or (up in NC_KQUANT_EXPERTS and down in NC_KQUANT_EXPERTS))]
    if unread:
        message = "tensor types %s are not read by the engine's loader (nc_gguf.hpp, nc_qtype_from_gguf)" % ", ".join(unread)
    elif mixed:
        message = ("block %d's experts are %s and %s: the engine takes MXFP4 and MXFP4, or two k-quants (nc_engine.cu:1859-1881)"
                   % (mixed[0], d["experts_by_layer"][mixed[0]][0], d["experts_by_layer"][mixed[0]][1]))
    else:
        message = "tensor types %s, experts %s" % ("+".join(sorted(d["quant"]["formats"])),
                                                   "+".join(sorted({t for pair in d["experts_by_layer"] for t in pair if t})) or "none")
    gates.append(gate("nemochonk_quant", not unread and not mixed, message, unread=unread, mixed=mixed))
    return gates


def _nc_memory(d: dict, ctx: Context) -> dict:
    """What the engine keeps where, before the context is chosen (engine/src/nemochonk/nc_engine.cu, the loader that the log's line 'dense=..., kv+scratch=..., experts=...'
    counts). On the card: the dense weights (every tensor that is not an expert and not token_embd.weight, which is read into RAM, nc_engine.cu:3421; an MXFP4 dense tensor
    is expanded to bf16, :1620), the MTP block's own tensors and K/V layer and the rows of the draft vocabulary (`mtp_draft_vocab`: ids x the bytes of a row of the LM head, as for llama.cpp) when drafts are on, a K/V cache of `max_context` tokens for each attention layer (K and V rows of
    the `--kv` type and the indexer's bf16 key row, nc_engine.cu:846-852), the indexer's score buffer, the chunk's buffers and the engine's workspace. Of what is left, less the
    HIP runtime's and the reserve, every MoE block gets the same number of expert slots (:4021-4046: the slots a layer holds is the room divided by what one slot of every
    MoE block costs). The experts are all held in anonymous RAM as well, whichever are in a slot (:1433, :1977: the host arena of each block)."""
    p, c, o = d["params"], ctx.costs, ctx.options
    kv = o.get("strata_nemochonk_kv") or "q4_0"
    chunk = int(o.get("strata_nemochonk_chunk") or c["strata_nemochonk_chunk_tokens"])
    trunk, heads, by_layer = p["trunk_layers"], p["kv_heads_by_layer"], d["bytes"]["experts_by_layer"]
    asked = o.get("strata_nemochonk_spec")
    drafts = bool(d.get("mtp")) and (c["strata_nemochonk_spec"] if asked is None else asked) > 0
    spec = int(c["strata_nemochonk_spec"] if asked is None else asked) if drafts else 0
    mtp_experts = by_layer[trunk] if len(by_layer) > trunk else 0
    mtp_own = max(0, d["bytes"]["mtp"] - mtp_experts)  # the MTP block's tensors that are not experts
    dense_formats = d["quant"]["dense_formats"]
    expansion = int(dense_formats.get("MXFP4", 0) * (2 * 32 / 17 - 1))
    dense = sum(dense_formats.values()) - d["bytes"]["token_embd"] - mtp_own + expansion  # the trunk's dense tensors, as they are on the card
    attention = sum(1 for h in heads[:trunk] if h) + (1 if drafts and len(heads) > trunk and heads[trunk] else 0)
    row = _nc_kv_row_bytes(p["head_dim"], kv)
    blocks = [by_layer[b] for b in range(min(trunk, len(by_layer))) if by_layer[b]] + ([mtp_experts] if drafts and mtp_experts else [])
    experts = p["num_experts"] or 0
    reserve_mib, others_mib = ctx.strata_reserve(int(c["strata_nemochonk_vram_reserve_mib"]))
    vocab = mtp_draft_vocab(d) if drafts else None  # the rows of the LM head that the drafts choose among, copied to the card (`--draft-vocab`)
    return {"kv": kv, "chunk": chunk, "spec": spec, "drafts": drafts, "attention": attention, "draft_vocab": vocab,
            "kv_per_token": attention * (2 * row + 2 * p["indexer_key_length"]) + 4 * min(chunk, NC_IDX_TILE),
            "dense": dense, "mtp_dense": mtp_own if drafts else 0, "reserve_mib": reserve_mib,
            "fixed": (c["strata_nemochonk_workspace_mib"] + c["strata_nemochonk_runtime_mib"] + reserve_mib + others_mib
                      + chunk * (c["strata_nemochonk_chunk_kib_per_token"] + (c["strata_nemochonk_mtp_chunk_kib_per_token"] if drafts else 0)) / 1024
                      + max(0.0, chunk * c["strata_nemochonk_dequant_kib_per_token"] / 1024 - c["strata_nemochonk_dequant_floor_mib"])
                      + (c["strata_nemochonk_mtp_workspace_mib"] if drafts else 0)) * MIB + dense + (mtp_own if drafts else 0) + (vocab["bytes"] if vocab else 0),
            "moe_blocks": len(blocks), "experts": experts, "slot_set": sum(blocks) / experts if experts else 0, "host_experts": sum(blocks),
            "token_embd": d["bytes"]["token_embd"]}


def _nc_room(memory: dict, ctx: Context, context: int):
    """VRAM bytes the expert slots can take at `context` tokens, negative when even the dense part does not fit; None without a reading."""
    if ctx.vram_bytes is None:
        return None
    return ctx.vram_bytes - memory["fixed"] - memory["kv_per_token"] * context


def _nc_slots(memory: dict, ctx: Context, context: int):
    """Experts a MoE block holds in VRAM at `context` tokens, of `memory["experts"]`; None without a reading."""
    room = _nc_room(memory, ctx, context)
    if room is None or not memory["slot_set"]:
        return None
    return min(memory["experts"], max(0, int(room // memory["slot_set"])))


def _nc_context(memory: dict, ctx: Context, limit: int, requested) -> int:
    """The context: `requested` or `strata_nemochonk_context_tokens`, never past the trained length, and not more than the card holds beside the dense part with the least
    slots a layer that the row needs (`strata_nemochonk_min_slots`): the K/V cache of the context comes first, the slots get what is left."""
    c = ctx.costs
    context = min(int(requested or c["strata_nemochonk_context_tokens"]), limit)
    floor = int(c["min_context_tokens"])

    def too_few(tokens: int) -> bool:
        slots = _nc_slots(memory, ctx, tokens)  # None: the card is not read, and no context is too long for it. 0 is a count like the others: no room for one slot
        return slots is not None and slots < c["strata_nemochonk_min_slots"]

    while context > floor and too_few(context):
        context = max(floor, _floor_to(context * 0.9, 1024))
    return context


def _nc_ram(memory: dict, ctx: Context) -> dict:
    """The anonymous RAM the engine holds at ready: the experts of every MoE block (all of them, whichever are in a VRAM slot), token_embd.weight and the engine's own memory;
    and what is left of the RAM available."""
    c, available = ctx.costs, ctx.ram_available_bytes
    held = memory["host_experts"] + memory["token_embd"] + int(c["strata_nemochonk_engine_ram_gib"] * GIB)
    return {"experts": memory["host_experts"], "token_embd": memory["token_embd"], "engine": int(c["strata_nemochonk_engine_ram_gib"] * GIB), "total": held,
            "left": None if available is None else available - held, "available": available}


def evaluate_strata_nemochonk(d: dict, ctx: Context) -> dict:
    """Mistral 5 Nano on Strata's NemoChonk engine (docs/multi-engine.md, "strata-nemochonk"). The engine reads the GGUF itself: it keeps the dense part, the K/V cache of
    the whole context and as many experts a layer as the card holds beside them in VRAM, and every expert in anonymous RAM, where the CPU computes the ones the card does not
    hold. A start that leaves less RAM than the floor, or a card with too few expert slots, is not eligible."""
    built = ctx.builds.get("strata-nemochonk", False)
    gates = _nc_model_gates(d)
    if not all(g["ok"] for g in gates):
        return _row(gates, [], {}, None, built, None)
    c, p = ctx.costs, d["params"]
    memory = _nc_memory(d, ctx)
    floor_context = int(c["min_context_tokens"])
    floor = _nc_room(memory, ctx, floor_context)
    need = None if floor is None else ctx.vram_bytes - floor
    gates.append(gate("vram_fit", floor is None or floor >= 0,
                      "the dense weights (%.1f GiB), the engine's working memory, the reserve and a %d-token K/V cache need %s of %s of VRAM"
                      % ((memory["dense"] + memory["mtp_dense"]) / GIB, floor_context, _usable_text(need), _usable_text(ctx.vram_bytes)),
                      kind="resource", need_gib=_gib(need), vram_gib=_gib(ctx.vram_bytes)))
    requested = ctx.options.get("max_context")
    trained = p.get("max_position_embeddings") or int(c["strata_nemochonk_context_tokens"])
    context = _nc_context(memory, ctx, trained, requested)
    slots = _nc_slots(memory, ctx, context)
    wanted = int(c["strata_nemochonk_min_slots"])
    gates.append(gate("expert_slots", slots is None or slots >= wanted,
                      "%s of %d experts a layer fit in VRAM at %d tokens (%d are the least)" % ("an unknown number" if slots is None else slots, memory["experts"], context, wanted),
                      kind="resource", slots=slots, experts=memory["experts"], min_slots=wanted))
    ram = _nc_ram(memory, ctx)
    floor_ram = c["strata_nemochonk_ram_left_gib"] * GIB
    gates.append(gate("ram_fit", ram["left"] is None or ram["left"] >= floor_ram,
                      "the engine holds %.1f GiB in RAM (%.1f GiB of experts, %.1f GiB of token_embd.weight, %.1f GiB of its other memory) and %s is available, leaving %s: "
                      "at least %g GiB must be left" % (ram["total"] / GIB, ram["experts"] / GIB, ram["token_embd"] / GIB, ram["engine"] / GIB, _usable_text(ram["available"]),
                                                       "an unknown amount" if ram["left"] is None else "%.1f GiB" % (ram["left"] / GIB), c["strata_nemochonk_ram_left_gib"]),
                      kind="resource", need_gib=_gib(ram["total"]), left_gib=_gib(ram["left"]), available_gib=_gib(ram["available"]), floor_gib=c["strata_nemochonk_ram_left_gib"]))
    in_slots = None if slots is None else slots * memory["moe_blocks"]
    total = memory["experts"] * memory["moe_blocks"]
    share = 0.0 if not total else 1.0 if in_slots is None else in_slots / total
    room = _nc_room(memory, ctx, context)
    used = None if room is None or slots is None else ctx.vram_bytes - max(0, room - slots * memory["slot_set"])
    tok_s = c["strata_nemochonk_decode_tok_s" if memory["drafts"] else "strata_nemochonk_decode_nomtp_tok_s"]
    assumptions = ["%g tok/s decode and %g tok/s prompt reading: the engine's own benchmark of 2026-12-18 on Mistral 5 Nano MXFP4_MOE at 1,048,576 tokens with q4_0 K/V, %s, "
                   "28 %% of the experts in VRAM (strata_nemochonk_decode_tok_s, strata_nemochonk_prefill_tok_s); another share is not extrapolated"
                   % (tok_s, c["strata_nemochonk_prefill_tok_s"], "MTP depth %d" % memory["spec"] if memory["drafts"] else "no drafts"),
                   "every expert is held in RAM (%.1f GiB), whichever are in a VRAM slot: %.1f GiB of anonymous RAM at ready" % (ram["experts"] / GIB, ram["total"] / GIB)]
    estimate = {"decode_tok_s": tok_s, "prefill_tok_s": c["strata_nemochonk_prefill_tok_s"],
                "memory": {"vram_gib": _gib(used), "ram_gib": _gib(ram["total"])}, "basis": "estimate",
                "residency": {"vram": round(share, 3), "ram": round(1.0 - share, 3), "ssd": 0.0},
                "cache_slots": [in_slots, total], "assumptions": assumptions}
    config = {"max_context": context, "kv": memory["kv"], "spec": memory["spec"], "chunk": memory["chunk"], "vram_reserve_mib": memory["reserve_mib"],
              "gpu": ctx.gpu_index, "draft_vocab": memory["draft_vocab"]["path"] if memory["draft_vocab"] else None}
    warnings = _hardware_warnings(ctx) + _not_built_warning("strata-nemochonk", ctx)
    if d.get("mtp") and not memory["drafts"]:
        warnings.append(warning("drafts_off", "the start asks for no drafts: the file has an MTP block, and the launcher drafts by default", asked=ctx.options.get("strata_nemochonk_spec")))
    if not d.get("mtp"):
        warnings.append(warning("no_mtp_block", "the file has no MTP block (nemochonk.nextn_predict_layers is %s): the engine drafts only with one, so this start has no drafts"
                                % p.get("nextn_predict_layers")))
    if memory["chunk"] not in NC_MEASURED_CHUNKS:
        warnings.append(warning("chunk_not_measured", "the prefill chunk is %d tokens: the engine's buffers were measured at %s tokens only, and are counted on their line"
                                % (memory["chunk"], " and ".join(str(n) for n in NC_MEASURED_CHUNKS)), chunk=memory["chunk"], measured=list(NC_MEASURED_CHUNKS)))
    asked = int(requested or c["strata_nemochonk_context_tokens"])
    if context < asked:
        warnings.append(_context_limited("%d tokens are wanted and %d is the most strata-nemochonk serves here: %s"
                                         % (asked, context, "the model's trained length" if context == trained else
                                            "the K/V cache of a longer context leaves fewer than %d experts a layer for the card" % wanted), asked, context, trained))
    return _row(gates, warnings, config, estimate, built, None)


# ---------------------------------------------------------------- llama.cpp

@functools.lru_cache(maxsize=None)
def _count_ids(path: str, mtime: float) -> int:
    with open(path) as stream:
        return sum(1 for line in stream if line.strip())


def mtp_draft_vocab(d: dict) -> dict | None:
    """The MTP draft vocabulary of the model's tokenizer (firemine/mtp_vocab/<model>-<pre>-<size>.txt), for a GGUF with
    an MTP head: {"path", "ids", "bytes"}, bytes being the LM-head rows llama.cpp copies into VRAM. None without a list
    for the tokenizer."""
    vocab = d.get("vocab") or {}
    if not d.get("mtp") or not (vocab.get("model") and vocab.get("pre") and vocab.get("size")):
        return None
    path = os.path.join(MTP_VOCAB_DIR, "%s-%s-%d.txt" % (vocab["model"], vocab["pre"], vocab["size"]))
    try:
        ids = _count_ids(path, os.path.getmtime(path))
    except OSError:
        return None
    return {"path": path, "ids": ids, "bytes": ids * (d.get("mtp_head_row_bytes") or 0)}


def _llama_backend_terms(flavour: str, costs: dict) -> tuple:
    """(VRAM bytes at any context, bytes per context token and per llama.cpp context) an engine takes beyond a Vulkan build, whose
    measurements every other llama_* constant comes from. The HIP builds' are measured on one model of the pinned build
    (docs/multi-engine.md, "llama.cpp: memory per context token"), and taken for the other builds too: its runtime takes about 1 GiB more
    at any context, and its compute buffers grow faster. The backend is the engine's (`LLAMA_FLAVOURS`), not a name."""
    if LLAMA_FLAVOURS[flavour] == "hip":
        return costs["llama_hip_workspace_mib"] * MIB, costs["llama_hip_compute_bytes_per_token"]
    return 0, 0


def _llama_builds(ctx: Context) -> dict:
    """What the launcher says of each llama.cpp engine's build (`options["llama_builds"]`, made from the adapters): {engine:
    {"architectures": the frozenset of GGUF architectures it reads, or None when its list is unknown, "patched": it carries firemine's
    patches, "draft_architectures": those whose MTP drafts read a draft vocabulary, or None when that is unknown, "defer_to": the engines
    it defers to}}. Empty for a matrix made without adapters: no build is then checked, and each is taken as the pinned one, with its
    patches."""
    return ctx.options.get("llama_builds") or {}


def _llama_patched(flavour: str, ctx: Context) -> bool:
    """Whether the engine's build carries firemine's patches (scripts/llama-patches): the MTP draft vocabulary and the expert read-ahead
    are theirs. On a build without them an option that asks for either would do nothing, so the row asks for neither."""
    build = _llama_builds(ctx).get(flavour)
    return build is None or build["patched"]


def _llama_drafts_among_a_list(flavour: str, ctx: Context, arch: str | None) -> bool:
    """Whether the MTP drafts of GGUF architecture `arch` read a draft vocabulary in the engine's build: patch 0001 loads the list for every model with a head, and only the graphs that a patch taught draft among
    it (`draft_architectures`, the build's `draft-vocabulary.txt`). For another one the list would take room on the card and change nothing. A patched build that does not say is taken to read it."""
    listed = (_llama_builds(ctx).get(flavour) or {}).get("draft_architectures")
    return _llama_patched(flavour, ctx) and (listed is None or arch in listed)


def llama_reads(engine: str, build: dict, arch: str | None) -> bool | None:
    """Whether the build of a llama.cpp engine reads GGUF architecture `arch`. A build's list is known (`build["architectures"]`, a
    frozenset: the `architectures.txt` its build script wrote), and says True or False, or unknown (None: a build that was not made yet, or
    was made before the list existed), and then the build is assumed to read what it read: None, found out by starting it, as ever. The
    architectures that overgear writes, `fm-...`, are assumed of the engines of `LLAMA_WRITTEN` alone, and nothing else is of them: a written
    model is offered those engines before they are built, and no other model is ever offered them."""
    listed = build["architectures"]
    if listed is not None:
        return arch in listed
    return None if llama_arch.written(arch) == (engine in LLAMA_WRITTEN) else False


def _llama_architecture_gate(flavour: str, arch: str, ctx: Context):
    """(the gate or None, the warnings) of whether this engine is the one to run GGUF architecture `arch` (`llama_reads`).
    - Its build does not read `arch`: the gate fails, and says which engines read it.
    - The engine defers to others (the second llama.cpp defers to the pinned one) and one of them reads `arch`, or has no list and is
      assumed to: the gate `architecture_deferred` fails, with its own code because the build does read the architecture and the model
      is refused for the sake of another engine's patches. An engine it defers to that does not exist reads nothing; one that is not built
      and has no list is assumed to read what it read all the same, and the message says it is not built, not that its list is missing.
    - The list is unknown and nothing is deferred to: no gate, a warning that the architecture was not checked."""
    builds = _llama_builds(ctx)
    build = builds.get(flavour)
    if build is None:
        return None, []
    listed = build["architectures"]

    def reads(other: str):  # as `llama_reads`, and False for what is no engine of this launcher
        return llama_reads(other, builds[other], arch) if other in builds else False

    if reads(flavour) is False:
        readers = [other for other in builds if other != flavour and reads(other)]
        if listed is not None:
            why = "it lists %d architecture%s" % (len(listed), "" if len(listed) == 1 else "s")
        elif flavour in LLAMA_WRITTEN:
            why = "it reads what overgear writes, %s..., and nothing else" % llama_arch.WRITTEN_PREFIX
        else:
            why = "overgear wrote it, and only its own build reads what it writes"
        message = "GGUF architecture '%s' is not read by the llama.cpp build of %s (%s)" % (arch, flavour, why)
        if readers:
            message += ": %s read%s it" % (" and ".join(readers), "" if len(readers) > 1 else "s")
        return gate("architecture", False, message, arch=arch, read_by=readers), []
    ahead = [other for other in build["defer_to"] if reads(other) is not False]
    if ahead:
        sure = [other for other in ahead if reads(other)]
        if sure:
            message = "%s runs on %s, which this build defers to" % (arch, " and ".join(sure))
        else:  # none of them has a list: they are assumed to read what they read before
            unbuilt = [other for other in ahead if not ctx.builds.get(other, False)]
            unlisted = [other for other in ahead if other not in unbuilt]
            assumed = []
            if unlisted:
                assumed.append("%s (%s no architectures)" % (" and ".join(unlisted), "their builds list" if len(unlisted) > 1 else "its build lists"))
            if unbuilt:
                assumed.append("%s (%s not built)" % (" and ".join(unbuilt), "they are" if len(unbuilt) > 1 else "it is"))
            message = "%s is assumed to run on %s, which this build defers to" % (arch, " and ".join(assumed))
        return gate("architecture_deferred", False, message, arch=arch, read_by=ahead), []
    if listed is None:
        return None, [warning("architecture_unchecked", "this llama.cpp build lists no architectures (architectures.txt, written by its "
                              "build script): whether it reads '%s' is found by starting it" % arch, arch=arch)]
    return gate("architecture", True, "%s is in the architectures that this llama.cpp build reads" % arch, arch=arch), []


def _llama_drafting(d: dict, ctx: Context, listed: bool) -> dict:
    """The drafts of a llama.cpp launch: {drafter, spec, draft_vocab, file, problem}. `drafter` is "mtp" (the GGUF's own MTP head,
    the default whenever it has one), "dflash2" or "dspark" (a drafter GGUF, `file`, of that kind: when the start option `llama_drafter` asks for it, and
    the default of a GGUF with no MTP head when one fits it, `llama_draft_model`, which App.decide looks for then) or None (no drafts); `spec` the most tokens
    a step drafts. Drafts are on whenever the model has a drafter (the user's rule): Muse-Glimmer-1.5-30B-Heretic Q4_K_M, a dense
    model with no head, decoded 76 to 125 % faster with its DFlash2 drafter than with none (llama-vulkan, 3 drafts, 2026-12-21,
    docs/multi-engine.md, "DFlash2 drafter"). An asked-for drafter that cannot run leaves the default in the row and the reason in
    `problem`: App.start_engine refuses such a start (`bad_options`) instead of starting with another drafter. So it does a GGUF with no head
    for which several drafters fit in the same place (`dflash2.Ambiguous`): nothing was asked for, but the default is not one file and no
    choice is made between them; the row has no drafts and the problem, and not the silence of a model with no drafter at all. The draft
    vocabulary is a patch of firemine's llama.cpp, written for each architecture: a build that does not read it for this one (`listed` False, `_llama_drafts_among_a_list`) has none. A start that asks for no drafts (the start option
    `spec` 0, `llama_spec`) has no drafter whatever the model has, and no problem: the engine loads neither the head nor a drafter file, so
    the row counts neither (a `spec` above 0 is a draft length, which changes no memory: `LlamaAdapter.plan_request` does not name it)."""
    if ctx.options.get("llama_spec") == 0:
        return {"drafter": None, "spec": None, "file": None, "problem": None, "draft_vocab": None}
    c, asked = ctx.costs, ctx.options.get("llama_drafter")
    mtp, file, problem = bool(d.get("mtp")), ctx.options.get("llama_draft_model"), None
    drafter = "mtp" if mtp else file["kind"] if file else None
    if asked in dflash2.KINDS:
        if file:
            drafter = file["kind"]
        else:
            problem = ctx.options.get("llama_draft_model_problem") or "no %s drafter is known for this model" % dflash2.NAMES[asked]
    elif asked == "mtp" and not mtp:
        problem = "this GGUF stores no MTP head (<arch>.nextn_predict_layers is not above 0)"
    elif not (asked or mtp or file) and isinstance(ctx.options.get("llama_draft_model_problem"), dflash2.Ambiguous):
        problem = ctx.options["llama_draft_model_problem"]
    spec = None
    if drafter == "mtp":
        spec = int(c["llama_mtp_draft_tokens"])
    elif drafter:
        spec = min(int(c["llama_%s_draft_tokens" % drafter]), file["most_drafts"])
    return {"drafter": drafter, "spec": spec, "file": file if drafter in dflash2.KINDS else None, "problem": problem,
            "draft_vocab": mtp_draft_vocab(d) if drafter == "mtp" and listed else None}


# The GGUF architectures whose loader marks `per_layer_token_embd.weight` TENSOR_READ_LAZY (src/models/<arch>.cpp at 1579b025). gemma3n
# creates the same tensor with flags 0: llama.cpp loads all of it, whatever its size, and so does the matrix (a gemma3n E4B in F16 has
# one of 4.4 GiB). The names are `general.architecture` values (src/llama-arch.cpp), not the source files' (hy_v4_flash.cpp is hy-v4-flash.cpp).
LLAMA_LAZY_TABLE_ARCHES = frozenset(("deepseek41", "qwen4exp", "gemma4", "hy_v4_flash"))


def _llama_kv_bytes(ctx: Context, flavour: str) -> float:
    """The bytes per K/V element of the engine's `kv_type` (llama.cpp: `-ctk`/`-ctv`), 2.0 (F16) when the adapters give none."""
    return (ctx.options.get("llama_kv_bytes") or {}).get(flavour, 2.0)


def llama_measured_with(d: dict, costs: dict, kv_bytes: float, drafter, ubatch=None, draft_ubatch=None) -> dict:
    """What a start is made with that decides, beside the model, what it holds of the card beyond the weights: {kv_bytes, ubatch, draft_ubatch, drafter}. Measured figures carry these keys
    (`Registry.set_measured`) and are used for a start that has the same ones (`_llama_measured`). `ubatch` and `draft_ubatch` are the start's options, None for the defaults; the two values
    are the micro-batches that the contexts then run with, `draft_ubatch` None when nothing drafts: llama-server's default for the draft context is the target's -ub, but for the MTP
    head's of the models that the launcher starts with their own (`evaluate_llama`)."""
    target, draft = _llama_ubatch(ubatch), None
    if drafter == "mtp" and d.get("arch") in LLAMA_HYBRID_KV_ARCHES:
        draft = _llama_draft_ubatch(costs, draft_ubatch)
    elif drafter:
        draft = _llama_ubatch(draft_ubatch or target)
    return {"kv_bytes": kv_bytes, "ubatch": target, "draft_ubatch": draft, "drafter": drafter}


def _llama_measured(d: dict, ctx: Context, flavour: str, drafter) -> dict | None:
    """What real starts of this model on this engine measured of the card's memory (`options["llama_measured"]`, {engine: figures}: `App.decide`), when this start is made with what they
    were made with; None, and the formula stands, for any other start and for a model with an indexer, whose buffers grow with the micro-batch that the plan chooses."""
    figures = (ctx.options.get("llama_measured") or {}).get(flavour)
    if not figures or _has_indexer(d):
        return None
    start = llama_measured_with(d, ctx.costs, _llama_kv_bytes(ctx, flavour), drafter, ctx.options.get("llama_ubatch"), ctx.options.get("llama_draft_ubatch"))
    return figures if all(figures.get(key) == value for key, value in start.items()) else None


def _llama_memory(d: dict, ctx: Context, flavour: str, measured: bool = True) -> dict:
    """The terms of a llama.cpp row's memory. With figures that real starts measured (`_llama_measured`; `measured` False leaves them out) `fixed` is what they held beside the weights, whole,
    and none of its parts is counted, and `usable` has a second reading: the most that one of those starts held, while the card has it free beside `llama_measured_margin_mib`, because the
    margins are for what nobody measured. `margined` is the room that the margins leave, which the expert cache is sized by: it takes what is left, and refuses nothing. The figures are of
    starts with the whole model on the card, or with whole layers of experts in the RAM: a dense model whose weights do not fit has the formula's terms."""
    c = ctx.costs
    drafting = _llama_drafting(d, ctx, _llama_drafts_among_a_list(flavour, ctx, d.get("arch")))
    draft_vocab, file = drafting["draft_vocab"], drafting["file"]
    figures = _llama_measured(d, ctx, flavour, drafting["drafter"]) if measured else None
    # llama_workspace_mib stands for the compute buffers' fixed part, assumed for every model; a model with kv source layers has it measured,
    # and the measurement is a floor under the assumption (llama_dsv41_compute_fixed_mib). A model with sliding-window layers has it measured
    # and replaces the assumption, with the window layers' cache, which is also fixed: both sized from -ub (`_llama_swa_terms`). For the models that have none measured
    # the assumption is what the buffers hold whatever the context at llama-server's -ub 512, and the rows that a start asks for past it are added (`_llama_rows`); the
    # mask of every row grows with the context and is in the cost of a token.
    workspace, window = c["llama_workspace_mib"], 0
    swa = _llama_swa_layout(d, c, drafting["drafter"])
    if swa:
        swa = _llama_swa_terms(d, c, _llama_kv_bytes(ctx, flavour), swa, _llama_ubatch(ctx.options.get("llama_ubatch")))
        workspace, window = 0, swa["fixed"]
    elif d["params"].get("kv_source_layers"):
        workspace = max(workspace, c["llama_dsv41_compute_fixed_mib"])
    elif d.get("arch") in LLAMA_HYBRID_KV_ARCHES and d["params"].get("kv_heads_by_layer"):  # its compute buffers are measured whole (the per-token terms)
        workspace = c["llama_nemochonk_workspace_mib"]
    recurrent = _llama_recurrent_bytes(d)  # a fixed part too: the state of the recurrent layers, which sit on the card whatever the context
    # `fixed` is what the engine itself holds beside the weights whatever the context: the row says it (`_llama_engine_vram`), and the plan takes it off the card with the
    # two margins, the runtime reserve and the desktop's, which no engine holds
    beyond = _llama_rows(d, c, drafting["drafter"], ctx.options.get("llama_ubatch"), ctx.options.get("llama_draft_ubatch"))[1]
    fixed = int(workspace * MIB + _llama_backend_terms(flavour, c)[0] + recurrent + window + beyond * _llama_row_activations(d, c))
    if figures:
        fixed = int(figures["beside_weights_bytes"])
    margins = (c["vram_runtime_reserve_mib"] + ctx.desktop_reserve_mib()) * MIB
    usable = margined = None if ctx.vram_bytes is None else ctx.vram_bytes - margins - fixed
    if figures and usable is not None and ctx.others_mib is not None:
        free = ctx.vram_bytes - (ctx.others_mib + int(c["llama_measured_margin_mib"])) * MIB
        usable = max(margined, min(figures["holds"]["vram_bytes"], free) - fixed)
    # llama.cpp reads input lookup tables on the CPU: the per-layer token embeddings of qwen4exp, and token_embd.weight
    # of every model (the log's "CPU_Mapped model buffer"; 272.81 MiB for Qwen4-35B-A3B). A model without output.weight
    # uses token_embd as its LM head too, and llama.cpp loads that copy on the GPU: nothing leaves the GPU's share then.
    # With an MTP draft vocabulary it also keeps a copy of the listed LM-head rows on the GPU.
    weights = d["bytes"]["weights"] + (draft_vocab["bytes"] if draft_vocab else 0)
    mtp = _llama_mtp_context(d, c, drafting["drafter"])
    if not mtp:  # the MTP block is loaded for MTP drafts only: not for a drafter, nor for a draft length of 0
        weights -= d["bytes"]["mtp"]
    embd_on_host = 0 if d["output_tied"] else d["bytes"]["token_embd"]
    # A table that llama.cpp marks lazy (LLAMA_LAZY_TABLE_ARCHES) and that is larger than its threshold is read from the file row by row
    # (`--lazy-mode auto`): the start holds none of it in RAM. It is no more on the GPU than a table that is loaded.
    host_only = d["bytes"]["host_only"]
    lazy = host_only if d["arch"] in LLAMA_LAZY_TABLE_ARCHES and host_only > c["llama_lazy_table_min_bytes"] else 0
    # llama-server copies the recurrent state into host memory for each context checkpoint (`llama_ctx_checkpoints`), and once more for the
    # speculative step of a model that drafts: anonymous memory that the weights mapped from the file cannot take
    checkpoints = (int(c["llama_ctx_checkpoints"]) + (1 if drafting["spec"] else 0)) * recurrent
    gpu_weights = weights - host_only - embd_on_host
    # A drafter file replaces the MTP head: llama.cpp does not load the MTP block (blk.<trunk>.*) when no MTP draft is asked for, and the drafter's
    # tensors and what it takes beside them are in VRAM instead (`llama_<kind>_context_mib`, or for a DFlash2 one whose target has sliding-window layers
    # the buffers measured with it, which grow with -ub: `_llama_swa_drafter_mib`; measured figures have it in `fixed`). `-ngld all` keeps it on the card,
    # and `_llama_placement` splits the layers of the target by what is left beside it; but the experts of one that has them stay on the host (-cmoed)
    # with those of a target that the card does not hold, unless the start says where they go
    drafter_gpu = drafter_host = 0
    if file:
        asked = ctx.options.get("llama_draft_cpu_moe")
        if asked if asked is not None else usable is not None and gpu_weights > usable:
            drafter_host = file["experts"]
        swa_drafter = swa and drafting["drafter"] == dflash2.DFLASH2
        beside = 0 if figures else _llama_swa_drafter_mib(c, swa["ubatch"]) if swa_drafter else c["llama_%s_context_mib" % drafting["drafter"]]
        drafter_gpu = file["bytes"] - drafter_host + int(beside * MIB)
        weights += drafter_gpu + drafter_host
        gpu_weights += drafter_gpu
    if figures and usable is not None and gpu_weights > usable and not (d["moe"] and d["bytes"]["experts"] and d["params"].get("layers")):
        return _llama_memory(d, ctx, flavour, measured=False)
    return {"usable": usable, "margined": margined, "weights": weights, "experts": d["bytes"]["experts"], "experts_prefix": _expert_prefix_sums(d, mtp),
            "lazy_table": lazy, "ram_tables": host_only - lazy + drafter_host, "gpu_weights": gpu_weights,
            "draft_vocab": draft_vocab, "drafting": drafting, "recurrent": recurrent, "checkpoints": checkpoints, "embd_on_host": embd_on_host,
            "swa": swa, "drafter_gpu": drafter_gpu, "drafter_host": drafter_host, "fixed": fixed, "measured": figures}


def _expert_prefix_sums(d: dict, mtp: bool) -> list:
    """The bytes of the experts of the first n layers, for n from 0 to `params.layers`, or to `params.trunk_layers` when the MTP block is not
    loaded (`mtp` false): its experts are then neither on the card nor in RAM. llama.cpp's --n-cpu-moe n keeps the experts of
    blk.0 to blk.<n-1> on the host and the others where the rest of the weights go, and layers differ in size (Unsloth's dynamic quants
    give them different types: on DeepSeek-V4.1-Flash UD-IQ1_S the first 36 layers hold 95.8 GiB and the last four 11,745 MiB, where an equal
    share of the total says 96.6 GiB and 10,988 MiB), so the n-th entry is the sum of those n layers and not n/layers of the total. The
    experts of a block past the last layer (an MTP block that block_count does not count) are in `bytes.experts` and in no entry: they stay
    where the weights are, as the matrix places them."""
    layers = d["params"].get("layers") or 0
    if not mtp:
        layers = min(layers, d["params"].get("trunk_layers") or layers)
    return list(itertools.accumulate((d["bytes"]["experts_by_layer"] + [0] * layers)[:layers], initial=0))


def _layers_that_must_leave(prefix: list, must_leave) -> int | None:
    """The N of --n-cpu-moe N: the fewest layers whose experts add up to `must_leave` bytes or more, None when all of them weigh less."""
    layers_out = bisect.bisect_left(prefix, must_leave)
    return layers_out if layers_out < len(prefix) else None


def _llama_dense_split(memory: dict, layers: int, kv: int = 0, beside: int = 0) -> dict:
    """{gpu_layers, host, host_context} of a dense model whose weights do not fit the card: `-ngl N` leaves the last N of its `layers` there and the others on the host, counted as equal
    shares. What the card holds of a drafter file (`-ngld all`) and its buffers stay there, so the layers go by what is left beside them. `kv` is the K/V of the context, which llama.cpp keeps where
    each layer is (`model.dev_layer(il)`, src/llama-kv-cache.cpp:217 of 1579b025) and which is shared among the layers as the weights are; `beside` is what else the context takes of the card,
    whichever layers are there. `host_context` is the K/V of the layers on the host."""
    drafter = memory["drafter_gpu"]
    target = memory["gpu_weights"] - drafter
    on_gpu = max(0, int((memory["usable"] - drafter - beside) * layers // (target + kv)))
    on_host = layers - on_gpu
    return {"gpu_layers": on_gpu, "host": memory["ram_tables"] + target * on_host // layers, "host_context": kv * on_host // layers}


def _llama_placement(d: dict, memory: dict) -> dict:
    """Where the weights go, by their size alone. A MoE model larger than the usable VRAM keeps the experts of whole
    layers in host RAM (--n-cpu-moe): the fewest first layers whose real sizes (`_expert_prefix_sums`) make the rest fit the card;
    a dense model keeps whole layers there (`_llama_dense_split`)."""
    usable, experts, tables = memory["usable"], memory["experts"], memory["ram_tables"]
    # `host` and the host-weights warning are for what decode reads from host memory (a PLE table that is loaded, the offloaded
    # experts or layers). token_embd, also left out of the GPU's share, is one row a token: no warning for it, and none for a table
    # that llama.cpp reads from the file (`lazy_table`).
    weights = memory["gpu_weights"]  # what could go to the GPU
    layers = d["params"].get("layers") or 0
    place = {"gpu_layers": None, "cpu_moe_layers": None, "host": tables, "host_context": 0, "fits": True}
    if usable is None or weights <= usable:
        return place
    place["fits"] = False
    if d["moe"] and experts and layers:
        prefix = memory["experts_prefix"]
        layers_out = _layers_that_must_leave(prefix, weights - usable)  # the bytes that do not fit the card leave in whole layers
        place["dense_fits"] = layers_out is not None  # not so when the card cannot hold what stays on it with every layer's experts out
        layers_out = len(prefix) - 1 if layers_out is None else layers_out
        place.update(cpu_moe_layers=layers_out, host=tables + prefix[layers_out])
    elif layers:
        place.update(_llama_dense_split(memory, layers))
    return place


LLAMA_UBATCHES = (512, 256, 128)  # llama-server's -ub for a model with an indexer, tried from the largest (512 is its default)
LLAMA_BATCH = llama_engine.LLAMA_BATCH  # llama-server's -b, which the launcher never passes


def _llama_ubatch(asked=None) -> int:
    """The micro-batch that a llama.cpp context runs with when a start asks for `asked` (-ub, --spec-draft-n-ubatch): llama-server's 512 for None, and never more than its -b, which
    llama.cpp cuts it to (src/llama-context.cpp:321 of 1579b025, :368 of b13448). No row above `LLAMA_BATCH` exists, and the matrix sizes none, whatever the kind of model."""
    return min(int(asked or LLAMA_UBATCHES[0]), LLAMA_BATCH)


def llama_steps_with(kv_bytes: float, config: dict) -> dict:
    """What decides, beside the model and the engine, in how large steps a start may read a prompt: {kv_bytes, ubatch, experts_on_host, drafter}, of a start with the options `config` (a row's). The figures of
    `Registry.set_steps` carry these keys. The drafter is one of them because the target's compute buffers hold what a drafter file reads of its layers, for every token of a step."""
    return {"kv_bytes": kv_bytes, "ubatch": _llama_ubatch(config.get("ubatch")), "experts_on_host": bool(config.get("cpu_moe_layers")), "drafter": config.get("drafter")}


def llama_steps(measured: list | None, kv_bytes: float, config: dict) -> str | None:
    """The start option `short_ubatch` that the figures of `overgear steps` (`Registry.steps`, of the engine) give a start with the options `config`: "" where no larger step fits, None where none are of such a start.
    A start with a longer context than theirs reserves no less, so the steps fit there too, and those of the longest one count; one with a shorter context reserves less, and has to be measured."""
    start = llama_steps_with(kv_bytes, config)
    usable = [figures for figures in measured or () if figures["context"] <= (config.get("max_context") or 0) and all(figures.get(key) == value for key, value in start.items())]
    if not usable:
        return None
    return ",".join("%d:%d" % tuple(step) for step in max(usable, key=lambda figures: figures["context"])["steps"])


def _has_indexer(d: dict) -> bool:
    p = d["params"]
    return all(p.get(key) for key in ("indexer_heads", "indexer_key_length", "indexer_block"))


def _llama_row_values(d: dict) -> int:
    """The K and V values that an attention layer caches for each token. They are counted from the header's `attention.key_length`, for V too, and a header without it is not sized. Only for a
    model whose cache stays f16 (`kv_f16_only`) are they what llama.cpp makes of the header, K and V apart (`head_sizes`; as many K/V heads as heads when it names none): the context that such a
    row suggests has to be the one that fits at two bytes a value. A header with the K/V heads of each layer is sized elsewhere or not at all, as it was."""
    p = d["params"]
    if llama_engine.kv_f16_only(d) and not p.get("kv_heads_by_layer"):
        return (p.get("num_key_value_heads") or p.get("num_attention_heads") or 0) * (p["head_sizes"]["key"] + p["head_sizes"]["value"])
    return 2 * (p.get("num_key_value_heads") or 0) * (p.get("head_dim") or 0)


def _llama_bytes_per_token(d: dict, costs: dict, kv_bytes: float, flavour: str, ubatch=None, drafter="mtp", draft_ubatch=None) -> float:
    """VRAM bytes llama.cpp needs per context token at `-ub ubatch`, 0 when the GGUF does not give the K/V geometry.

    K and V rows of `kv_bytes` per element in every attention layer: all layers, or one in `full_attention_interval`
    for the hybrid Qwen3.5 family, whose other layers keep a constant-size state (qwen4exp's MTP layer is one more
    such layer, which the division by the interval rounds up to). The MTP block's layer is one of them only when the head drafts: llama.cpp does
    not load the block for a start with no drafts, whose layers are the trunk's (Qwen3.5-4B Q8_0 with a head, `spec` 0, 131072 tokens:
    5,964,390,400 bytes on the card, 8 layers of K/V and not 9, 2026-12-08).

    A model with an indexer (qwen4exp's sparse attention) costs more, in two ways, both measured on 1579b025 with
    Qwen4-35B-A3B at -ctk/-ctv q4_0 (docs/multi-engine.md):
    - the indexer's cache, a row of 2 x indexer_key_length values of the K/V type per token and attention layer;
    - compute buffers that grow with the context, in every llama.cpp context: the target's and, with MTP drafts, the
      draft's. The indexer scores take ubatch x indexer heads x 4 bytes per pooled key, one key per `indexer_block`
      tokens, and `llama_compute_bytes_per_token` is the rest of the growth. `ubatch` is the -ub the launch passes
      (`_llama_plan` chooses it); None is llama-server's default, 512. llama-hip's compute buffers grow faster than
      Vulkan's: `llama_hip_compute_bytes_per_token` more in each context (`_llama_backend_terms`). The MTP head's draft context
      is the second one; a drafter file (`drafter` "dflash2" or "dspark") has none that grows: its window is fixed, and its buffers are the
      constant `llama_<kind>_context_mib` of `_llama_memory`. For a DFlash2 one, beside a head, the formula is not exact: the layer count still includes the MTP
      block's attention layer, which llama.cpp does not load then either (720 bytes a token too many for Qwen4-35B-A3B), and the growth with
      `ubatch` is taken per context as for MTP (1,024 bytes a token for each 256), where DFlash2 measured 1,324 after the load and 1,919
      after a long prompt; at 524288 tokens the two errors leave the formula 0.31 GB under the card at -ub 512 after the load and 0.77 GB
      under it after an 89,516-token prompt, covered by the runtime reserve and the workspace (docs/multi-engine.md, "DFlash2 drafter",
      Memory).
    Counting the K/V rows alone (6.3 KB a token) the launcher would pick a context that overflows the card for this
    model (12.6 KB a token with these terms at -ub 512, 9.5 at -ub 128); Vulkan then places buffers in system memory
    without a word and decode falls from about 175 to 72 tok/s.

    A model with kv source layers (deepseek41) is a different kind: see `_llama_source_layers_bytes`. So is nemochonk, whose header names
    the K/V heads of each layer: see `_llama_hybrid_bytes`. Another architecture whose header holds that array (nemotron_h, granitehybrid,
    lfm2) is not sized from it (`LLAMA_HYBRID_KV_ARCHES`): what its layers cache is what its own code says, and it costs 0 a token, as it did
    before the array was read (`num_key_value_heads` is no number for an array). So is a model whose header says that some layers attend to a
    sliding window and which layers (`_llama_swa_layout`): only its full-attention layers cache a row for every token, and the mask of their
    attention is what grows beside them: see `_llama_swa_bytes`.

    Every other model costs its K/V rows and, for each row of the micro-batch of each of its llama.cpp contexts (`_llama_rows`), the mask of a token's K/V cell,
    `llama_swa_mask_row_bytes`: 1,024 bytes a token at -ub 512, 2,048 with the MTP head's context."""
    p = d["params"]
    if p.get("kv_source_layers"):
        return _llama_source_layers_bytes(d, costs, kv_bytes, flavour)
    if d.get("arch") in LLAMA_HYBRID_KV_ARCHES and p.get("kv_heads_by_layer"):
        return _llama_hybrid_bytes(d, costs, kv_bytes, flavour, ubatch, drafter, draft_ubatch)
    swa = _llama_swa_layout(d, costs, drafter)
    if swa:
        return _llama_swa_bytes(d, costs, kv_bytes, flavour, ubatch, swa)
    mtp, blocks = _llama_mtp_context(d, costs, drafter), p.get("layers") or 0
    if not mtp and drafter not in dflash2.KINDS:  # no drafts: the MTP block is not loaded and its layer caches nothing (a drafter file beside a head keeps it in the count: above)
        blocks = p.get("trunk_layers") or blocks
    layers, contexts = math.ceil(blocks / (p.get("full_attention_interval") or 1)), 2 if mtp else 1
    per_token = layers * _llama_row_values(d) * kv_bytes
    if not per_token:
        return per_token
    if not _has_indexer(d):  # no scores and no compute term of the indexer's kind, but llama-hip's buffers still grow faster than Vulkan's, in every context
        return (per_token + contexts * _llama_backend_terms(flavour, costs)[1]
                + _llama_rows(d, costs, drafter, ubatch, draft_ubatch)[0] * costs["llama_swa_mask_row_bytes"])
    scores = _llama_ubatch(ubatch) * p["indexer_heads"] * 4 / p["indexer_block"]
    return (per_token + layers * 2 * p["indexer_key_length"] * kv_bytes
            + contexts * (scores + costs["llama_compute_bytes_per_token"] + _llama_backend_terms(flavour, costs)[1]))


def _llama_kv_rows_bytes(d: dict, costs: dict, kv_bytes: float, flavour: str, drafter) -> float:
    """The K/V rows among the bytes of a context token (`_llama_bytes_per_token`), which llama.cpp keeps where their layer is, on the card or on the host. They are the one part of a token's
    cost that goes by the bytes of a K/V value, for every kind of model (an indexer's keys are rows of that type too): so they are what a token costs more with values twice as large. The
    masks, the scores and the rest of the compute buffers cost the same with any K/V type, and are on the card whichever layers are there."""
    once, twice = (_llama_bytes_per_token(d, costs, factor * kv_bytes, flavour, None, drafter) for factor in (1, 2))
    return twice - once


# The rows a kv source layer owns per context token, by its code in `<arch>.attention.compress_ratios` (deepseek41): 2 is a row every two
# tokens (CSA), 1 a row every token (HCA); 0, window only, owns none. Checked against the engine's log at 524288 tokens: CSA 270.00 MiB
# and HCA 180.00 MiB, exactly (docs/multi-engine.md, "llama.cpp: memory per context token").
SOURCE_LAYER_ROWS = {0: 0.0, 1: 1.0, 2: 0.5}


def _llama_source_layers_bytes(d: dict, costs: dict, kv_bytes: float, flavour: str) -> float:
    """`_llama_bytes_per_token` of a GGUF with kv source layers (`<arch>.attention.kv_source_layers`, DeepSeek-V4.1-Flash: layers 2, 8, 14
    and 20 of 40). Only those layers own K/V; the others read theirs, and keep a sliding window and rotation buffers of a size that does
    not depend on the context. A row is `key_length` + `indexer.key_length` values, K only, of the K/V type: 640 at q4_0 0.5625 bytes
    a value. Three CSA layers (a row every two tokens) and one HCA (a row a token) give 1,600 values, 900 bytes a token. On top of that
    the compute buffers of one llama.cpp context grow by `llama_dsv41_compute_bytes_per_token` (measured without drafts: the file has no
    MTP head), and llama-hip's by its own term, assumed here as it is for a model with an indexer: HIP was measured on Qwen4-35B-A3B
    only. Measured at llama-server's default `-ub 512`, which is what a launch without -ub uses and what the plan gives (`_has_indexer`
    is false: two pooling ratios, no one block). 0 when the header does not give what the arithmetic needs (a code it does not know, a
    source layer without a code, either of the two key lengths missing)."""
    p = d["params"]
    if not (p.get("head_dim") and p.get("indexer_key_length")):  # a row is both key lengths: with one of them missing nothing is sized
        return 0.0
    codes, row = p.get("compress_codes") or [], p["head_dim"] + p["indexer_key_length"]
    values = 0.0
    for layer in p["kv_source_layers"]:
        rows = SOURCE_LAYER_ROWS.get(codes[layer]) if 0 <= layer < len(codes) else None
        if rows is None:
            return 0.0
        values += rows * row
    return values * kv_bytes + costs["llama_dsv41_compute_bytes_per_token"] + _llama_backend_terms(flavour, costs)[1]


# The two -ub that the sliding-window terms of COST_CONSTANTS were measured at, llama-server's default and the largest it has (`LLAMA_BATCH`): between them each term is the
# line through the two values, and under the first the value of the first
LLAMA_SWA_UBATCHES = (512, 2048)
# llama_kv_cache_iswa pads its window cache to this many cells (src/llama-kv-cache-iswa.cpp:73 of 1579b025: GGML_PAD(min(n_ctx, n_swa x n_seq + n_ubatch), 256))
LLAMA_SWA_PAD = 256


def _llama_swa_layout(d: dict, costs: dict, drafter) -> dict | None:
    """{window, swa, full}: the window in tokens, and how many layers of the trunk attend to it and how many to the whole context, for a GGUF whose
    header says both (`params.sliding_window` and `params.swa_layers`, from `<arch>.attention.sliding_window_pattern`). Only the layers of the trunk count; a
    drafter's layers are its own file. None, and the model is sized as one whose layers all attend to the whole context (`_llama_bytes_per_token`), when:
    - the header gives no window or no pattern (an architecture's own pattern is in llama.cpp's code, not read from here), the pattern puts every layer or none on
      the window, or there is no K/V geometry to count rows from;
    - the model is of a kind that has a path of its own: kv source layers, the K/V heads of each block, an indexer (its -ub is chosen), the recurrent layers of
      `full_attention_interval`;
    - the launch has the MTP head's own llama.cpp context, whose cache and compute buffers nothing measured here counts. These cases keep the whole-model arithmetic, which
      is over what the window saves: the side on which a start holds."""
    p = d["params"]
    flags, window, trunk = p.get("swa_layers"), p.get("sliding_window"), p.get("trunk_layers") or p.get("layers") or 0
    if not (flags and window and window > 0 and trunk and len(flags) >= trunk and p.get("num_key_value_heads") and p.get("head_dim")):
        return None
    if (p.get("kv_source_layers") or (d.get("arch") in LLAMA_HYBRID_KV_ARCHES and p.get("kv_heads_by_layer")) or _has_indexer(d)
            or p.get("full_attention_interval") or _llama_mtp_context(d, costs, drafter)):
        return None
    on_window = sum(1 for flag in flags[:trunk] if flag)
    if not 0 < on_window < trunk:
        return None
    return {"window": int(window), "swa": on_window, "full": trunk - on_window}


def _llama_swa_row_bytes(d: dict, kv_bytes: float) -> float:
    """The K and V rows of one token in one attention layer of the model, whichever kind of attention the layer has: its K/V heads' `key_length` and
    `value_length` values of the K/V type (the key's again when the header gives no value length)."""
    p = d["params"]
    return p["num_key_value_heads"] * (p["head_dim"] + (p.get("value_dim") or p["head_dim"])) * kv_bytes


def _llama_fa_scratch(d: dict, memory: dict, costs: dict, plan: dict) -> dict | None:
    """The F16 copy of the K/V that llama.cpp's Vulkan backend (patches 0039 to 0041) makes for each attention node of 64 rows or more: 2 bytes for each K and V
    value of one layer (`_llama_swa_row_bytes(d, 2.0)`: 1,024 bytes a token for 2 K/V heads of 128 + 128) and each token cached, in one buffer that the layers use in
    turn. It is no term of the context's size: the engine makes it only while `llama_fa_scratch_reserve_mib` stay free, and reads the K/V in place, slower, past that.
    `tokens` is about where that begins for a start of `plan`, by what the row says the engine holds (`_llama_engine_vram`: layers left on the host are not in it). None
    when nothing can be said (a header without the values, a card that cannot be read, a plan that predicts no memory)."""
    p, usable, held = d["params"], memory["usable"], _llama_engine_vram(memory, plan)
    if usable is None or held is None or not (p.get("num_key_value_heads") and p.get("head_dim")):
        return None
    row, context = _llama_swa_row_bytes(d, 2.0), held["context"]
    spare = costs["vram_runtime_reserve_mib"] - costs["llama_vulkan_peak_mib"] + costs["display_margin_mib"] - costs["llama_fa_scratch_reserve_mib"]
    left = usable + memory["fixed"] - held["vram_bytes"] + spare * MIB  # `usable` has the fixed part taken off, and `vram_bytes` counts it
    return {"row_bytes": int(row), "mib": max(0, int(min(left, context * row) // MIB)), "tokens": max(0, min(context, int(left // row)))}


def _llama_swa_line(ubatch: int, at_512: float, at_2048: float) -> float:
    """The value at `ubatch` of the line through the two measured values, at LLAMA_SWA_UBATCHES; under 512, where nothing was measured, the value of 512."""
    low, high = LLAMA_SWA_UBATCHES
    return at_512 + (at_2048 - at_512) * (max(ubatch, low) - low) / (high - low)


def _llama_swa_drafter_mib(costs: dict, ubatch: int) -> float:
    """MiB that a DFlash2 drafter takes beyond its file next to a target with sliding-window layers at `-ub ubatch`: 807 at 512 and 2844 at 2048
    (`llama_dflash2_swa_context_mib` and `llama_dflash2_swa_context_2048_mib`), and the line between them, which is over the one start measured between
    (-ub 1024) because the growth is convex."""
    return _llama_swa_line(ubatch, costs["llama_dflash2_swa_context_mib"], costs["llama_dflash2_swa_context_2048_mib"])


def _llama_swa_terms(d: dict, costs: dict, kv_bytes: float, layout: dict, ubatch: int) -> dict:
    """What a model with sliding-window layers (`_llama_swa_layout`) keeps on the card whatever its context, at `-ub ubatch`: the cache of its window layers
    and the compute buffers' fixed part. llama.cpp gives the window layers a cache of n_swa + n_ubatch cells (padded to LLAMA_SWA_PAD), which does not
    grow with -c: 2,560 cells of 39 layers x 288 bytes, 27.42 MiB, at -ub 512 and 43.88 MiB at 2048 in the log of the model that the terms were
    measured on; the compute buffers' fixed part is the line through `llama_swa_compute_fixed_mib` and `llama_swa_compute_fixed_2048_mib` between
    the two -ub that were measured, and `llama_swa_compute_fixed_mib` under 512, where nothing was measured: the line followed downwards would take
    less than llama.cpp's graph is known to reserve (41 MiB at -ub 128), and the cut would come out of the runtime reserve. `fixed` is what `_llama_memory`
    adds to its reserve in place of `llama_workspace_mib`'s assumption."""
    cells = -(-(layout["window"] + ubatch) // LLAMA_SWA_PAD) * LLAMA_SWA_PAD
    row = _llama_swa_row_bytes(d, kv_bytes)
    cache = int(layout["swa"] * row * cells)
    compute = int(_llama_swa_line(ubatch, costs["llama_swa_compute_fixed_mib"], costs["llama_swa_compute_fixed_2048_mib"]) * MIB)
    return {**layout, "ubatch": ubatch, "row_bytes": row, "cells": cells, "cache": cache, "compute": compute, "fixed": cache + compute}


def _llama_swa_bytes(d: dict, costs: dict, kv_bytes: float, flavour: str, ubatch, layout: dict) -> float:
    """`_llama_bytes_per_token` of a GGUF with sliding-window layers: the K and V rows of its full-attention layers, which cache every token (13 of the
    52 layers of the model that the terms were measured on: 3,744 bytes a token at q4_0, to the digit of the engine's log), and the mask of their attention,
    `llama_swa_mask_row_bytes` for each row of the micro-batch (`ubatch`, llama-server's 512 when none is passed): 1,024 bytes a token at -ub 512, the one
    term of the compute buffers that grows with the context. The window layers' rows and the buffers' fixed part do not grow: `_llama_swa_terms`. The
    engine has one llama.cpp context here (no MTP head's: `_llama_swa_layout`), and llama-hip's compute buffers grow faster than Vulkan's by
    `llama_hip_compute_bytes_per_token`, which was measured on another model and is taken as it is for any."""
    return (layout["full"] * _llama_swa_row_bytes(d, kv_bytes) + _llama_ubatch(ubatch) * costs["llama_swa_mask_row_bytes"]
            + _llama_backend_terms(flavour, costs)[1])


def _llama_mtp_context(d: dict, costs: dict, drafter) -> bool:
    """Whether the launch drafts with the GGUF's own MTP head, which llama.cpp gives a llama.cpp context of its own beside the target's: a
    second set of compute buffers, and a K/V cache for the MTP block's attention layer when it has one."""
    return bool(drafter == "mtp" and d.get("mtp") and int(costs["llama_mtp_draft_tokens"]))


def _llama_rows(d: dict, costs: dict, drafter, ubatch=None, draft_ubatch=None) -> tuple:
    """(rows, beyond): the micro-batch rows of a start, summed over its llama.cpp contexts, and those of them that are past llama-server's 512. The contexts are the target's
    (`ubatch`, -ub) and, when the MTP head drafts, the draft's (`draft_ubatch`, --spec-draft-n-ubatch, whose default is the target's -ub). They are what a model with no measured terms
    of its own pays beside `llama_workspace_mib`, the part of its buffers that does not grow with the context: every row has a mask of the K/V, for every context token
    (`_llama_bytes_per_token`), and a row past 512 its activations (`_llama_row_activations`, `_llama_memory`), which up to 512 are in the workspace. (0, 0) for the kinds
    whose terms are their own: a sliding window and an indexer count -ub themselves, and so does nemochonk on HIP (on Vulkan its starts did not grow with -ub); deepseek41's growth
    past 512 was measured and is not planned for (`llama_dsv41_compute_bytes_per_token`)."""
    p = d["params"]
    if (p.get("kv_source_layers") or (d.get("arch") in LLAMA_HYBRID_KV_ARCHES and p.get("kv_heads_by_layer")) or _has_indexer(d)
            or _llama_swa_layout(d, costs, drafter)):
        return 0, 0
    contexts = [_llama_ubatch(ubatch)] + ([_llama_ubatch(draft_ubatch or ubatch)] if _llama_mtp_context(d, costs, drafter) else [])
    return sum(contexts), sum(max(0, rows - LLAMA_UBATCHES[0]) for rows in contexts)


def _llama_row_activations(d: dict, costs: dict) -> int:
    """The bytes that a row of the micro-batch takes in a context's compute buffers beside its mask, for a GGUF with no measured terms of its own: `llama_ubatch_row_hidden_bytes` for
    each value of the hidden size, or, when that is more, the peak of a MoE layer: two F32 outputs of the hidden size for each expert that a token uses, and two more. The larger of
    the two and not their sum: the buffers are as large as the graph's peak, which is in one layer (the ladders of `llama_ubatch_row_hidden_bytes`)."""
    p = d["params"]
    used = p.get("num_experts_per_tok") or 0
    return (p.get("hidden_size") or 0) * max(costs["llama_ubatch_row_hidden_bytes"], 4 * (2 * used + 2) if used else 0)


def _llama_hybrid_kv_bytes(d: dict, kv_bytes: float, mtp: bool) -> float:
    """The K/V bytes of a context token of a GGUF whose header gives the K/V heads of each block (`<arch>.attention.head_count_kv` as an
    array: 0 on a recurrent layer, which holds a state and no K/V). Nemochonk, Mistral 5 Nano: 8 of the 40 trunk blocks are attention layers
    with one K/V head of 256 values, and the 41st block is the MTP block, a ninth attention layer whose cache is in the MTP context and
    is allocated for MTP drafts only. Per attention layer: the heads' K and V (`key_length` and `value_length` values each) and the indexer's
    key (`indexer.key_length` values, one head, K only: llama.cpp's llama_memory_hybrid_idx) of the K/V type: 640 values, 360 bytes at q4_0
    (src/llama-memory-hybrid-idx.cpp, llama-kv-cache.cpp of b13448 read, not measured on this machine; docs/multi-engine.md). 0 when the
    header does not give what the sum needs: a length missing, or an array that is not one entry per block.

    The plan's ruling gives a layer's cost as (key_length + value_length + indexer.key_length) x bytes, which is the case of one K/V head, the
    only one nemochonk has. For a layer of `count` heads this sums `count` x (key_length + value_length) and the indexer's key once: a K/V
    head holds its own K row and V row, and the indexer cache is built as one key head whatever the layer's K/V heads
    (src/llama-memory-hybrid-idx.cpp:53 of b13448 sets every layer's head count to 1), so the heads multiply K and V and not the indexer's key."""
    p = d["params"]
    heads, trunk = p["kv_heads_by_layer"], p.get("trunk_layers")
    key, value = p.get("head_dim"), p.get("value_dim")
    if not (key and value and trunk and len(heads) == p.get("layers")):
        return 0.0
    layers = heads[:trunk] + (heads[trunk:] if mtp else [])
    return sum(count * (key + value) + (p.get("indexer_key_length") or 0) for count in layers if count) * kv_bytes


def _llama_draft_ubatch(costs: dict, requested=None) -> int:
    """The micro-batch of the MTP draft context that a row is planned for: the start option `draft_ubatch`, else `llama_draft_ubatch`."""
    return _llama_ubatch(requested or costs["llama_draft_ubatch"])


def _llama_hybrid_bytes(d: dict, costs: dict, kv_bytes: float, flavour: str, ubatch=None, drafter="mtp", draft_ubatch=None) -> float:
    """`_llama_bytes_per_token` of a GGUF with the K/V heads of each block in its header (nemochonk): the K/V rows of its attention layers
    (`_llama_hybrid_kv_bytes`) and, when it has an indexer, the compute buffers' growth in every llama.cpp context (the target's and, with
    MTP drafts, the draft's). The terms are fitted to the VRAM of the starts that were measured on Mistral 5 Nano (2026-12-18, exploration):
    - on llama-next-hip each micro-batch row costs a byte count for every cached token: `llama_nemochonk_hip_target_row_bytes` (6: the
      indexer's F32 scores and the F16 mask the top-k builds from them, src/models/nemochonk.cpp:346-351) times `ubatch` (llama-server's
      512 when none is passed) in the target's context, and `llama_nemochonk_hip_draft_row_bytes` (4) times `draft_ubatch`
      (--spec-draft-n-ubatch, `_llama_draft_ubatch`: its default is the target's -ub) in the draft's, and `llama_compute_bytes_per_token` is
      the rest of each context's growth;
    - on llama-next-vulkan the growth did not depend on either micro-batch in the two starts that were measured, and is
      `llama_nemochonk_vulkan_compute_bytes_per_token` in each context.
    The recurrent layers' state does not grow with the context: `_llama_recurrent_bytes`. The plan does not shrink -ub for this model
    (`_has_indexer` is false: no pooling block); a start option `ubatch` is planned as asked (`_llama_plan`)."""
    mtp = _llama_mtp_context(d, costs, drafter)
    per_token = _llama_hybrid_kv_bytes(d, kv_bytes, mtp)
    if not (per_token and d["params"].get("indexer_key_length")):
        return per_token
    if LLAMA_FLAVOURS[flavour] == "hip":
        target = _llama_ubatch(ubatch) * costs["llama_nemochonk_hip_target_row_bytes"] + costs["llama_compute_bytes_per_token"]
        draft = _llama_draft_ubatch(costs, draft_ubatch) * costs["llama_nemochonk_hip_draft_row_bytes"] + costs["llama_compute_bytes_per_token"]
    else:
        target = draft = costs["llama_nemochonk_vulkan_compute_bytes_per_token"]
    return per_token + target + (draft if mtp else 0)


# The architectures whose per-block K/V heads (`<arch>.attention.head_count_kv` as an array) the matrix sizes a context token from
# (`_llama_hybrid_kv_bytes`): the geometry is read from nemochonk's code, with its indexer and its MTP block. Another hybrid architecture
# writes the same array and keeps its layers' own caches and states, which this arithmetic does not know.
LLAMA_HYBRID_KV_ARCHES = frozenset(("nemochonk",))

# The architectures whose recurrent layers hold llama.cpp's gated DeltaProduct state, sized by llama-hparams.cpp's n_embd_r and n_embd_s from
# `<arch>.ssm.*`; the recurrent layers of any other architecture hold what its own code says, and the matrix does not size them.
LLAMA_DELTA_PRODUCT_ARCHES = frozenset(("nemochonk",))
DELTA_PRODUCT_HOUSEHOLDERS = 3  # householder updates of a layer: fixed in nemochonk's loader (src/models/nemochonk.cpp)


def _llama_recurrent_bytes(d: dict) -> int:
    """The bytes of a launch's recurrent state, which does not grow with the context: each recurrent layer of the trunk (a block with no K/V
    heads; the MTP block has none) holds, per sequence and in F32 whatever -ctk and -ctv, `(d_conv - 1) x (q + 3 x (q + d_inner))` values of
    convolution state with q = group_count x state_size, and `state_size^2 x group_count` of the state. Mistral 5 Nano: 50,688 and 393,216
    values a layer, 1,775,616 bytes, 32 layers, 54.19 MiB for the one sequence the launcher runs (-np 1). Taken from the target's context
    only (src/llama-model.cpp:3577 of b13448). 0 for another architecture, and for a header without the sizes."""
    p = d["params"]
    sizes = [p.get(key) for key in ("ssm_conv_kernel", "ssm_group_count", "ssm_state_size", "ssm_inner_size")]
    heads, trunk = p.get("kv_heads_by_layer"), p.get("trunk_layers")
    if d.get("arch") not in LLAMA_DELTA_PRODUCT_ARCHES or not (heads and trunk and all(sizes)):
        return 0
    conv, group, state, inner = sizes
    q = group * state
    values = (conv - 1) * (q + DELTA_PRODUCT_HOUSEHOLDERS * (q + inner)) + state * state * group
    return sum(1 for count in heads[:trunk] if not count) * values * 4


# ---------------------------------------------------------------- the expert cache of llama.cpp

# The cache (docs/multi-engine.md, "The expert cache"; upstream's docs/moe-cache.md, src/llama-moe-cache.cpp and common/arg.cpp of
# ~/.cache/firemine/llama.cpp-next) keeps the most used experts of the layers whose experts stay in host RAM in a buffer on the card. What the
# matrix reads from the source of b13448, each with its place (the early cache of the first pinned build, b12977, src/llama-moe-cache.cpp:597-730, has the same layers, groups and
# banks, with the spare slots inside `--moe-cache-mib`, and neither the lookup on the device nor the borrowed buffers: a row that asks for it is made with the same terms):
# - `--n-cpu-moe N` puts the experts of blocks 0 to N-1 in host memory, and a layer is cached only when all of its experts are there
#   (llama-moe-cache.cpp:1254). Layers with the same expert layout share one group of slots, one LRU (:1036, :1292).
# - `--moe-cache-mib` is split among the groups by the host bytes of their experts (:1397) and each takes the most slots whose banks fit
#   (:1399). A bank is a tensor of `n_slots + n_zero + 1` experts (:1332): one more slot than the cache holds for the matmul that reads past
#   the last expert, and, with a CPU share, `n_zero = min(n_expert_used, 64)` slots that stay zero (:1331), in every group.
# - The device keeps the state of the lookup within the graph for each group: `n_expert x n_layer` I32 (map), F32 (crf) and I64 (last_use), and
#   an I32 list of 4 x slots (:2053-2056). Small.
# - HIP and CUDA lend the cache the part of their compute buffer that only large ubatches use: the last layers of the largest group move there
#   (:2637-2736), in what remains of the buffer after the graph of a small ubatch and a quarter of that (llama-context.cpp:1088-1091). That
#   memory is the compute buffer the matrix already counts, so it adds cached experts for no VRAM, and the matrix plans none for it. A Vulkan
#   buffer has a size limit, and lends nothing (:2591); a Vulkan start needs a lookup on the host.
# - The MTP draft context has no cache (common/speculative.cpp:3256 sets its size to 0), and the borrowed layers leave out the nextn block
#   (:2660). The experts of the MTP block therefore stay on the card with the dense weights, as in the start that was measured (`--n-cpu-moe 38`
#   for Nano: blocks 0 to 37 hold the last trunk block's experts, blk.40 is the MTP block's).
# - The draft context does not share the target's compute buffers when the cache borrows them (llama-context.cpp:942): two sets of compute
#   buffers, as `_llama_bytes_per_token` counts for an MTP draft.
LLAMA_PROMPT_CACHE_MIB = 8192  # llama-server's own --cache-ram (cache_ram_mib, common/common.h:685 of b13448 and of b12977): the row passes -cram for any other size
CACHE_LOOKUP_TOKENS = 8  # src/llama-moe-cache.cpp:1100, max_in_graph: the largest ubatch that looks the cache up within the graph
CACHE_STEP_MIB = 64  # the plan's --moe-cache-mib is a multiple of this, rounded down
LOAD_NONE, LOAD_MMAP = "none", "mmap"  # the values of -lm that the plan uses (engines/llama.py LOAD_MODES)


def _llama_plans_cache(flavour: str, ctx: Context) -> bool:
    """Whether the matrix plans an expert cache for the engine's build by itself (`llama.<engine>.moe_cache`): a matrix made without adapters
    plans none, and a row is made as before."""
    build = _llama_builds(ctx).get(flavour)
    return bool(build and build.get("moe_cache"))


def _llama_cache_want(flavour: str, ctx: Context) -> dict:
    """What a row asks of the cache beyond the constants: whether one is planned for the build unasked, and the start options that change the plan
    (`App.decide(..., request)`): the draft micro-batch, a cache size, a load mode, the target's -ub, the prompt cache's size and the layers whose experts
    stay on the host (--n-cpu-moe)."""
    options = ctx.options
    return {"planned": _llama_plans_cache(flavour, ctx), "ctx": ctx, "draft_ubatch": options.get("llama_draft_ubatch"),
            "mib": options.get("llama_cache_mib"), "load_mode": options.get("llama_load_mode"), "ubatch": options.get("llama_ubatch"),
            "prompt_cache_mib": options.get("llama_prompt_cache_mib"), "cpu_moe_layers": options.get("llama_cpu_moe_layers")}


def _llama_pinned_ram(memory: dict, host: int, ctx: Context, requested, prompt_asked=None) -> dict:
    """The RAM of the pinned load mode (`-lm none`), with an expert cache or without: `host` (the experts that stay on the host, or a dense model's layers with their K/V), the tables
    llama.cpp loads, token_embd.weight, the context checkpoints' copies, `llama_cache_engine_ram_gib` and llama-server's prompt cache are all anonymous memory that the kernel cannot evict,
    and what is left of the RAM available must be at least `llama_cache_ram_left_gib`. The prompt cache is the one term that the launcher sets (`-cram`): the start option's size
    when it is given, else `llama_pinned_prompt_cache_mib` (at most `llama_prompt_cache_mib`, llama-server's own 8 GiB) or the most that leaves that floor when that is
    less, so that a long run of different prompts cannot fill the RAM that the pinned experts leave and the size is the same one while MemAvailable moves. The mode is the start option's when it is given, else `none` when that
    holds and `mmap` (the file mapped: page cache, which can be dropped) when it does not."""
    c, available = ctx.costs, ctx.ram_available_bytes
    held = host + memory["embd_on_host"] + memory["ram_tables"] + memory["checkpoints"] + int(c["llama_cache_engine_ram_gib"] * GIB)
    floor, default = int(c["llama_cache_ram_left_gib"] * GIB), int(c["llama_prompt_cache_mib"])
    if prompt_asked is not None:
        prompt = int(prompt_asked)
    else:  # `llama_pinned_prompt_cache_mib` while the RAM leaves that much above the floor: the plan does not follow MemAvailable until the mode is close to not holding
        prompt = min(default, int(c["llama_pinned_prompt_cache_mib"]))
        if available is not None:
            prompt = max(0, min(prompt, _floor_to((available - held - floor) / MIB, CACHE_STEP_MIB)))
    held += prompt * MIB
    left = None if available is None else available - held
    holds = left is None or left >= floor
    return {"mode": requested or (LOAD_NONE if holds else LOAD_MMAP), "host": host, "held": held, "left": left, "available": available, "holds": holds,
            "floor": floor, "asked": bool(requested), "prompt_cache_mib": prompt, "prompt_cache_asked": prompt_asked is not None}


def _llama_cache_buffer_cap(d: dict, costs: dict, served: list, n_expert: int, n_zero: int):
    """The most `--moe-cache-mib` (in MiB) that a Vulkan device's buffer limit lets the expert cache take, or None when no limit applies. The cache keeps
    one bank for each expert tensor of a layer group, a tensor of `n_slots + n_zero + 1` experts (src/llama-moe-cache.cpp:1332), and a Vulkan buffer
    holds at most `llama_vulkan_max_buffer_mib` less 4 bytes: so the group's largest tensor sets its slots, and the cache is those slots of every
    tensor. The engine splits the cache among the groups by the bytes each keeps in host memory (:1397), so a group's cap is its slots times its
    expert bytes, scaled back by its share of the host bytes; the cache's is the smallest of them. `bytes.expert_largest_by_layer` is the largest
    expert tensor of each block (a descriptor made before it was read counts the whole block as one tensor, the cautious reading)."""
    limit = int(costs["llama_vulkan_max_buffer_mib"]) * MIB - 4
    largest_by_block = d["bytes"].get("expert_largest_by_layer") or []
    by_block = d["bytes"].get("experts_by_layer") or []
    host = sum(served)
    caps = []
    for size in sorted(set(served)):
        blocks = [block for block, bytes_ in enumerate(by_block) if bytes_ == size and block < len(largest_by_block)]
        largest = max((largest_by_block[block] for block in blocks), default=size)
        slots = limit // (largest / n_expert) - n_zero - 1
        in_group = served.count(size) * size
        caps.append(slots * (size / n_expert) * host / in_group / MIB)
    return int(min(caps)) if caps else None


def _llama_cache_plan(d: dict, memory: dict, costs: dict, flavour: str, target: int, per_token: float, want: dict):
    """The expert cache plan for a MoE model whose experts do not all fit the card, on an engine whose build has the cache: every expert block of the
    trunk stays in host RAM (the cache serves them; the MTP block's stay on the card) and the VRAM that is left goes to the cache. None when
    the model has no such experts, or when the dense weights and the context leave less than the cache needs to be of use (the whole layers
    plan then stands).

    VRAM, in bytes: `usable` (the card less the reserve: `vram_runtime_reserve_mib`, the workspace, the activations of the micro-batch rows
    past 512, the display, llama-hip's 965 MiB, the recurrent state) - the weights that stay on the card (the dense part and the MTP block's experts) - the context (K/V and compute buffers
    at `per_token`) - `llama_cache_margin_mib` - the cache's state on the device - its extra slots = the cache, rounded down to
    `CACHE_STEP_MIB`. A start option `llama_cache_mib` is the cache instead, and the row warns when it leaves less than the margin.

    A start that asks for more layers on the host than the trunk's (`want["cpu_moe_layers"]`) has the MTP block's experts there too (`beyond`): they are held in RAM with the others, and
    the room that they leave on the card is not given to the cache, whose size stays the one that the plan has for any such start.

    A build that the matrix plans no cache for unasked (`want["planned"]` false: the early cache) keeps llama-server's own way of loading the host weights, the mapped file, and no share
    of the misses for the CPU unless the start asks for them: the start differs from the one without a cache by the cache alone."""
    p, c = d["params"], costs
    by_block = d["bytes"].get("experts_by_layer") or []
    trunk = p.get("trunk_layers") or p.get("layers") or len(by_block)
    served = [b for b in by_block[:trunk] if b]
    n_expert, used, n_layer = p.get("num_experts"), p.get("num_experts_per_tok"), p.get("layers")
    if not (served and n_expert and used and n_layer and memory["margined"] is not None):
        return None
    n_cpu_moe = max(i for i, b in enumerate(by_block[:trunk]) if b) + 1  # --n-cpu-moe N: blocks 0 to N-1; the last of them holds experts
    host, hip = sum(served), LLAMA_FLAVOURS[flavour] == "hip"
    prefix = memory["experts_prefix"]
    beyond = max(0, prefix[min(int(want["cpu_moe_layers"] or 0), len(prefix) - 1)] - host)
    ram = _llama_pinned_ram(memory, host + beyond, want["ctx"], want["load_mode"] or (None if want["planned"] else LOAD_MMAP), want["prompt_cache_mib"])
    share = c["llama_cache_cpu_share"] if hip and want["planned"] and ram["mode"] == LOAD_NONE else 0.0
    n_zero = min(used, 64) if share else 0
    groups = sorted(set(served))  # one group for each expert layout; the sizes stand for them
    slot_bytes = {size: size / n_expert for size in groups}
    extra = int(sum((n_zero + 1) * slot_bytes[size] for size in groups))
    state = (len(groups) + (1 if hip else 0)) * 16 * n_expert * n_layer  # each group, and the borrowed one on HIP
    margin = int(c["llama_cache_margin_mib"] * MIB)
    on_card = memory["gpu_weights"] - host
    context = int(target * per_token)
    # The card's use by other clients is read, and moves with the desktop: the cache is planned as if they held `llama_cache_desktop_mib` at the least (a card that is not read has no
    # reading to follow), so that it is not the reading that sizes it (`memory["margined"]` has the reading and its margin taken off already)
    desktop = want["ctx"].desktop_reserve_mib() if want["ctx"].others_mib is not None else None
    allowance = 0 if desktop is None else max(0, int(c["llama_cache_desktop_mib"]) - desktop) * MIB
    free = memory["margined"] - allowance - on_card - context - margin - state - extra
    useful = int(-(-CACHE_LOOKUP_TOKENS * used * max(slot_bytes.values()) // MIB))  # the slots that the largest ubatch of the lookup selects
    cap = None if hip else _llama_cache_buffer_cap(d, c, [b for b in by_block[:trunk] if b], n_expert, n_zero)  # a Vulkan buffer has a size limit
    mib = int(want["mib"]) if want["mib"] is not None else min(_floor_to(free / MIB, CACHE_STEP_MIB), int(host // MIB))
    if want["mib"] is None and cap is not None:
        mib = min(mib, _floor_to(cap, CACHE_STEP_MIB))
    if want["mib"] is None and mib < useful:
        return None
    return {"n_cpu_moe": n_cpu_moe, "host": host, "beyond": beyond, "mib": mib, "mode": ram["mode"], "ram": ram, "cpu_share": share, "threads": int(c["llama_cache_threads"]) if share else None,
            "n_zero": n_zero, "groups": len(groups), "slot_bytes": max(slot_bytes.values()), "fraction": min(1.0, mib * MIB / host),
            "tight": want["mib"] is not None and mib * MIB > free, "free": free, "useful_mib": useful, "buffer_cap_mib": cap,
            "buffer_limit_mib": int(c["llama_vulkan_max_buffer_mib"]), "over_buffer": cap is not None and mib > cap, "planned": want["planned"],
            "terms": {"usable": memory["margined"], "on_card": on_card, "context": context, "margin": margin, "state": state, "extra": extra}}


def _llama_cache_room(d: dict, memory: dict, costs: dict, flavour: str, plan: dict, want: dict):
    """The `--moe-cache-mib` of a start like the row's whose card holds an expert cache where `plan` keeps whole layers with their experts: the size that `_llama_cache_plan` gives one, for the row's context and
    micro-batch. None for a row that keeps no experts on the host or has a cache, and when the room is too small for a cache to be of use. It is what a start can ask for (`moe_cache_mib`), and overgear's
    knob `moe_cache` does: a cache of another size would be compared with layers that took more of the card, or less."""
    if plan.get("cache") or not plan["cpu_moe_layers"] or not plan["per_token"]:
        return None
    cache = _llama_cache_plan(d, memory, costs, flavour, plan["max_context"], plan["per_token"], {**want, "mib": None})
    return cache["mib"] if cache else None


def _llama_plan(d: dict, memory: dict, costs: dict, kv_bytes: float, flavour: str, requested=None, want=None) -> dict:
    """The context, the -ub and where the weights go: {max_context, ubatch, gpu_layers, cpu_moe_layers, host, host_context, dense_fits, limited}, `per_token` (the VRAM bytes of a
    context token that the plan was made with, 0 when the header sizes none), `trained` when what limits the context is the model's trained length, and `asked_layers`
    ({"asked", "needed"}) when a start asked for the layers whose experts stay on the host (`_llama_asked_layers`: the plan's own count is `needed`). `host_context` is the K/V of the
    layers of a dense model that stay on the host, whichever dense model it is: llama.cpp keeps it where the layer is.
    `_llama_plan_for` makes the plan for the context, the -ub, the cache, the load mode and the prompt cache that the start asked for; the layers it asked for are judged against it.
    A context past the trained length is planned as that length: llama-server gives its slot no more tokens whatever -c is (`server_context_impl::n_ctx_slot`, tools/server/server-context.cpp:5052 of
    1579b025 and :5343 of b13448), so the rest would be K/V that no request can use, and a client that was told of it would be refused by the server."""
    trained = d["params"].get("max_position_embeddings")
    past = bool(requested and trained and int(requested) > trained)
    plan = _llama_plan_for(d, memory, costs, kv_bytes, flavour, trained if past else requested, want)
    if past and not plan["limited"]:  # a card that holds less than the trained length is what limits the context, and the plan says so already
        plan.update(limited=True, trained=True)
    asked = (want or {}).get("cpu_moe_layers")
    if asked is None or not (d["moe"] and memory["experts"] and d["params"].get("layers")):  # a model with no experts has none to keep on the host
        return plan
    return _llama_asked_layers(memory, plan, int(asked))


def _llama_asked_layers(memory: dict, plan: dict, asked: int) -> dict:
    """`plan` judged against a start that asks for `asked` layers with their experts on the host (the start option `cpu_moe_layers`, --n-cpu-moe), as `ubatch` is planned as asked.
    `plan["cpu_moe_layers"]` is the fewest first layers whose real sizes make the weights and the context fit the card, and with the expert cache it is every block of the trunk, which the
    cache serves: it is what the start `needed`. A start that asks for fewer leaves more weights on the card than the plan computed to fit, and the row says so (`asked_layers`, which
    `evaluate_llama` makes a gate of, and which `_llama_engine_vram` counts those weights by). One that asks for more keeps the experts of those layers on the host: the VRAM is free and
    the host weights, which the RAM gate counts, are the larger: with the expert cache they are the MTP block's experts beside those that the cache serves (`_llama_cache_plan`)."""
    prefix = memory["experts_prefix"]
    layers = min(asked, len(prefix) - 1)
    needed = plan["cpu_moe_layers"] or 0
    found = {**plan, "asked_layers": {"asked": asked, "needed": needed}}
    if layers <= needed:
        return found
    return {**found, "cpu_moe_layers": layers, "host": memory["ram_tables"] + prefix[layers]}


def _llama_plan_for(d: dict, memory: dict, costs: dict, kv_bytes: float, flavour: str, requested=None, want=None) -> dict:
    """The plan of `_llama_plan` for the context, the -ub, the cache, the load mode and the prompt cache that a start asked for, before its layers are judged.

    The target context is `requested` (an explicit start option: the decision is made again for it) or `context_cap_tokens`,
    bounded by the model's context length and never under `llama_context_tokens`. A context token costs what `_llama_bytes_per_token` says, or what real starts of the model measured
    (`_llama_measured`), whatever its header sizes.
    - A model with an indexer gets the largest -ub of LLAMA_UBATCHES whose weights and context (`_llama_bytes_per_token`) fit
      the card whole, else the smallest: the compute buffers that grow with the context are what -ub shrinks, at the price of
      reading prompts slower (docs/multi-engine.md, "llama.cpp: memory per context token"). A model with kv source layers has no
      one pooling block (`_has_indexer`): no -ub, its compute growth is measured at llama-server's default. Nor has one with the K/V heads
      of each layer in its header (nemochonk): its compute growth is counted at the default 512, and whether -ub should shrink for it
      is for a measurement to say (`_llama_hybrid_bytes`). Nor has one with sliding-window layers in its header: its mask and its fixed
      terms are sized for the -ub that the start asks for, llama-server's 512 when it asks for none (`_llama_swa_layout`). Nor has any other
      model: the rows that a start asks for are counted (`_llama_rows`).
    - A MoE model whose target does not fit whole even then, on an engine that the matrix plans an expert cache for (`want["planned"]`) or for a start that asks for one (`want["mib"]`), keeps the experts of
      every trunk block in host RAM and gives the VRAM that is left to the cache (`_llama_cache_plan`; `plan["cache"]`). Without a cache, or
      when the dense weights and the context leave it too little to be of use, it keeps the experts of whole layers in host RAM
      (--n-cpu-moe N, the fewest first layers whose real sizes make weights and context fit): the context comes first. If the experts of
      every layer in RAM still leave too little VRAM, the context is what fits (`limited`).
    - A dense model keeps `llama_context_tokens`, or the whole-VRAM context when that is more, and offloads layers (-ngl N) by
      its weights alone (and the drafter file, on the card beside them); an explicit context is taken as asked, except for a model with
      sliding-window layers and one that real starts measured, whose terms are measured. When its weights fit the card, its explicit context is judged against the room, and the row is
      `limited` to what fits; when they do not, the context of a model with sliding-window layers has its room before the layers do, and the row is `limited` only when no count of layers
      holds it."""
    p = d["params"]
    limit = p.get("max_position_embeddings") or costs["llama_context_tokens"]
    base = int(min(costs["llama_context_tokens"], limit))
    target = int(requested) if requested else max(base, int(min(costs["context_cap_tokens"], limit)))
    usable = memory["usable"]
    asked_ubatch = (want or {}).get("ubatch")
    choices = (int(asked_ubatch),) if asked_ubatch else LLAMA_UBATCHES if _has_indexer(d) else (None,)  # a start option `ubatch` is the plan's, not one of its choices
    drafter, measured = memory["drafting"]["drafter"], memory["measured"]
    draft_ubatch = (want or {}).get("draft_ubatch")
    per = {ubatch: float(measured["context_bytes_per_token"]) if measured else _llama_bytes_per_token(d, costs, kv_bytes, flavour, ubatch, drafter, draft_ubatch) for ubatch in choices}
    place = _llama_placement(d, memory)  # by the weights alone
    plan = {**place, "max_context": int(requested) if requested else base, "ubatch": None, "dense_fits": place.get("dense_fits", True),
            "limited": False, "per_token": per[choices[0]]}
    if usable is None or not per[choices[0]]:  # nothing to size a context from
        return plan
    room = usable - memory["gpu_weights"]
    for ubatch in choices:  # whole on the card: the largest -ub that reaches the target
        if room >= target * per[ubatch]:
            return {**plan, "gpu_layers": None, "cpu_moe_layers": None, "host": memory["ram_tables"], "max_context": target,
                    "ubatch": ubatch, "dense_fits": True, "per_token": per[ubatch]}
    ubatch = choices[-1]
    plan.update(ubatch=ubatch, per_token=per[ubatch])
    experts, layers = memory["experts"], p.get("layers") or 0
    if not (d["moe"] and experts and layers):  # a dense model
        swa, floor = memory["swa"], int(costs["min_context_tokens"])
        if not requested and place["fits"]:
            plan["max_context"] = max(base, int(min(target, _floor_to(room / per[ubatch], 1024))))
        elif requested and place["fits"] and (swa or measured):
            # The terms of a model with sliding-window layers are measured (`_llama_swa_terms`), and so are the figures of real starts: an explicit context is judged against the room
            # as the plan's own is, and the row says the most that fits: a start at a context that does not (1,048,576 and 524,288 tokens at -ub 2048 filled the card and spilled; on
            # HIP such a start fails) is refused as a MoE model's is. The context of a dense model with no such terms is still taken as asked.
            plan.update(limited=True, max_context=max(floor, int(_floor_to(room / per[ubatch], 1024))))
        elif swa and not place["fits"]:
            # Layers stay on the host, and by the weights alone (`place`) the others would leave the context no room. Its K/V goes with the layers that cache every token, the mask of
            # their attention and llama-hip's growth are on the card whichever layers are there
            kv = swa["full"] * swa["row_bytes"]
            beside, room = per[ubatch] - kv, usable - memory["drafter_gpu"]
            if room < plan["max_context"] * beside:  # not with every layer on the host
                plan.update(limited=True, dense_fits=room >= floor * beside, max_context=max(floor, int(_floor_to(max(0, room) / beside, 1024))))
            plan.update(_llama_dense_split(memory, layers, int(plan["max_context"] * kv), int(plan["max_context"] * beside)))
            plan["per_token"] = beside + kv * plan["gpu_layers"] / layers  # what the card pays for a token of this plan
        elif not place["fits"] and layers:
            # Any other dense model keeps its split, by the weights alone, and its context as asked: what the K/V of the layers on the host takes of the RAM is for the gate of the pinned load
            # mode, which counts all that the start holds there
            kv = int(plan["max_context"] * _llama_kv_rows_bytes(d, costs, kv_bytes, flavour, drafter))
            plan["host_context"] = kv * (layers - plan["gpu_layers"]) // layers
        return plan
    if want and (want["planned"] if want["mib"] is None else want["mib"]):  # a cache of 0 asked for is no cache: the whole layers plan below
        cache = _llama_cache_plan(d, memory, costs, flavour, target, per[ubatch], want)
        if cache:
            return {**plan, "gpu_layers": None, "cpu_moe_layers": cache["n_cpu_moe"], "host": memory["ram_tables"] + cache["host"], "max_context": target,
                    "dense_fits": True, "cache": cache}
    prefix = memory["experts_prefix"]
    layers_out = _layers_that_must_leave(prefix, target * per[ubatch] - room)  # the fewest first layers that free what the context needs
    if layers_out is not None:
        return {**plan, "gpu_layers": None, "cpu_moe_layers": layers_out, "host": memory["ram_tables"] + prefix[layers_out],
                "max_context": target, "dense_fits": True}
    layers = len(prefix) - 1
    room = usable - (memory["gpu_weights"] - prefix[layers])  # the experts of every layer that is loaded in RAM
    floor = int(costs["min_context_tokens"])
    return {**plan, "gpu_layers": None, "cpu_moe_layers": layers, "host": memory["ram_tables"] + prefix[layers], "limited": True,
            "max_context": max(floor, int(min(target, _floor_to(max(0, room) / per[ubatch], 1024)))),
            "dense_fits": room >= floor * per[ubatch]}


def _llama_engine_vram(memory: dict, plan: dict) -> dict | None:
    """The VRAM that the engine of a row will hold once it is ready: {vram_bytes, fixed_bytes, context_bytes_per_token, context, from}, with `vram_bytes` =
    `fixed_bytes` + round(`context` x `context_bytes_per_token`), and `from` "measured" when the two costs are the figures of real starts (`_llama_measured`), else "formula". They are the terms of the plan's own test of what fits (`_llama_plan_for`: the weights on the card and the
    context against `usable`), so that a measurement which disagrees is a fault of the plan: `fixed_bytes` is the weights placed on the card (all of them but the
    layers or the experts that `plan["host"]` keeps in host memory), the drafter with its buffers among them, and `memory["fixed"]`; the runtime reserve and the desktop's are not
    in it, because no engine holds them. The engine is the one of the row's `config`, but for a start that asked for fewer layers of experts on the host than the plan needs
    (`asked_layers`): that row is refused (the gate `host_layers`) and its `config` has the plan's count, and the figure is the start's as it was asked, with the experts of the other
    layers on the card: it is what an arm that ran so can be compared with (its plan was another: a constant or the desktop's use moved since). None when the header sizes no context token,
    and for a plan with an expert cache, whose size is the room that is left: it predicts nothing. For a dense model with layers on the host (`gpu_layers`) and no sliding-window layers the
    figure is over by the K/V of those layers: llama.cpp keeps it beside them, and the plan's cost of a context token counts every layer's."""
    if not plan["per_token"] or plan.get("cache"):
        return None
    per_token, context = float(plan["per_token"]), int(plan["max_context"])
    on_host, layers = plan["host"] - memory["ram_tables"], plan.get("asked_layers")
    if layers and layers["asked"] < layers["needed"]:
        on_host = memory["experts_prefix"][layers["asked"]]
    fixed = int(memory["gpu_weights"] - on_host + memory["fixed"])
    return {"vram_bytes": fixed + round(context * per_token), "fixed_bytes": fixed, "context_bytes_per_token": per_token, "context": context,
            "from": "measured" if memory["measured"] else "formula"}


def _language_model_gate(d: dict) -> dict:
    """llama.cpp and Strata generate text: a diffusion model (an image or video denoiser) is not theirs, but of the engine of its family (media.py)."""
    media = d.get("media")
    return gate("language_model", not media, "a language model" if not media else
                "%s is an image or video model (%s): the %s engine runs it" % (d.get("name"), media["label"], media["engine"]),
                kind=media["kind"] if media else None)


def _layers_text(count: int) -> str:
    return "%d layer%s" % (count, "" if count == 1 else "s")


def _llama_layers_gate(plan: dict, memory: dict) -> dict:
    """The gate `host_layers` of a start that asked for the layers whose experts stay on the host (`_llama_asked_layers`): it holds when the start keeps at least as many layers
    on the host as the plan needs, and says the plan's count when it does not. The count is the fewest first layers whose real sizes make the weights and the context fit the card
    less its runtime reserve at the -ub the start has; with the expert cache it is every block of the trunk, which the cache serves."""
    asked, needed = plan["asked_layers"]["asked"], plan["asked_layers"]["needed"]
    ubatch = _llama_ubatch(plan["ubatch"])
    if plan.get("cache"):
        why = "the expert cache serves the experts of the %d blocks of the trunk that stay in host RAM" % needed
    else:
        why = "%s the fewest whose experts leave room on the card (%s usable) for the weights that stay on it and for this context at -ub %d" % (
            _layers_text(needed) + (" is" if needed == 1 else " are"), _usable_text(memory["usable"]), ubatch)
    if asked >= needed:
        message = "--n-cpu-moe %d keeps the experts of %s on the host: %s" % (asked, _layers_text(asked), why)
    else:
        message = ("--n-cpu-moe %d keeps the experts of %s on the host and the plan needs at least %d: %s, so fewer leaves more on the card than the matrix computed to fit "
                   "(HIP does not spill into system memory: the start fails, at the load or at the first long prompt; Vulkan spills it into system memory and decode slows)"
                   % (asked, _layers_text(asked), needed, why))
    return gate("host_layers", asked >= needed, message, "resource", asked=asked, needed=needed, ubatch=ubatch, vram_gib=_gib(memory["usable"]))


def _llama_pinned_gate(ram: dict, memory: dict, weights: str) -> dict:
    """The gate `memory` of a row in the pinned load mode (`-lm none`; `ram` is `_llama_pinned_ram`'s): the host weights (`weights`: experts or layers) are anonymous pinned memory, so the
    RAM available must hold them and still leave `llama_cache_ram_left_gib` free. The message says what is held and why the mode is this one."""
    held = ("%.1f GiB of host %s, %.1f GiB of token_embd.weight and tables, %.2f GiB of context checkpoints, %.1f GiB of the prompt cache (-cram %d) and "
            "%.1f GiB of the engine's other memory"
            % (ram["host"] / GIB, weights, (memory["embd_on_host"] + memory["ram_tables"]) / GIB, memory["checkpoints"] / GIB, ram["prompt_cache_mib"] * MIB / GIB,
               ram["prompt_cache_mib"], (ram["held"] - ram["host"] - memory["embd_on_host"] - memory["ram_tables"] - memory["checkpoints"]
                                        - ram["prompt_cache_mib"] * MIB) / GIB))
    why = ("asked for; " if ram["asked"] else "") + ("at least the %g GiB that must stay free" if ram["holds"] else "under the %g GiB that must stay free") % (ram["floor"] / GIB)
    left = "an unknown amount" if ram["left"] is None else "%.1f GiB" % (ram["left"] / GIB)
    return gate("memory", ram["holds"], "load mode none (pinned, not evictable) holds %.1f GiB in RAM (%s) and %s is available, leaving %s: %s"
                % (ram["held"] / GIB, held, _usable_text(ram["available"]), left, why), "resource", host_gib=_gib(ram["host"]),
                held_gib=_gib(ram["held"]), left_gib=_gib(ram["left"]), floor_gib=_gib(ram["floor"]), load_mode=ram["mode"],
                ram_gib=_gib(ram["available"]), checkpoints_gib=_gib(memory["checkpoints"]), prompt_cache_mib=ram["prompt_cache_mib"])


def _llama_card_short(memory: dict, plan: dict) -> str:
    """Why a start does not fit the card with every layer in host RAM, or with the experts of every layer there (`dense_fits` false): what stays on the card all the same, which is a MoE
    model's other weights, the drafter with its buffers and the least context (the plan's own then; none when the header sizes no context token), against the VRAM that is usable. No RAM
    makes up for it, so none is named."""
    experts, drafter = plan["cpu_moe_layers"] is not None, memory["drafter_gpu"]
    parts = []
    if experts:
        parts.append("the weights beside the experts (%.2f GiB)" % ((memory["gpu_weights"] - memory["experts_prefix"][-1] - drafter) / GIB))
    if drafter:
        parts.append("the drafter (%.2f GiB with its buffers)" % (drafter / GIB))
    if plan["per_token"]:
        parts.append("the least context (%d tokens)" % plan["max_context"])
    return "%s %s not fit the card even with every %s in host RAM: %.2f GiB of VRAM are usable" % (
        " and ".join(parts), "do" if experts or len(parts) > 1 else "does", "expert" if experts else "layer", max(0, memory["usable"]) / GIB)


def _llama_cache_warnings(plan: dict, flavour: str, d: dict) -> list:
    """What the row says of its expert cache plan: the terms of the card, the load mode and why, and what was not measured."""
    cache = plan["cache"]
    t, ram, hip = cache["terms"], cache["ram"], LLAMA_FLAVOURS[flavour] == "hip"
    terms = {"cache_mib": cache["mib"], "usable_gib": _gib(t["usable"]), "on_card_gib": _gib(t["on_card"]), "context_gib": _gib(t["context"]),
             "margin_gib": _gib(t["margin"]), "state_mib": round(t["state"] / MIB, 2), "extra_slots_mib": round(t["extra"] / MIB, 1),
             "free_mib": int(cache["free"] // MIB), "load_mode": cache["mode"], "cpu_moe_layers": plan["cpu_moe_layers"],
             "slots": int(cache["mib"] * MIB // cache["slot_bytes"]), "fraction": round(cache["fraction"], 3), "buffer_cap_mib": cache["buffer_cap_mib"],
             "prompt_cache_mib": ram["prompt_cache_mib"]}
    if cache["mode"] == LOAD_NONE:
        mode = "pinned (-lm none)"
    elif not cache["planned"]:
        mode = "mapped (-lm mmap)"
    elif ram["asked"]:
        mode = "mapped (-lm mmap, as asked)"
    else:
        mode = ("mapped (-lm mmap): pinned would hold %.1f GiB and leave %s of the RAM, under the %g GiB that must stay free"
                % (ram["held"] / GIB, _usable_text(ram["left"]), ram["floor"] / GIB))
    mtp_block = " with the MTP block's, whose room on the card stays free" if cache["beyond"] else "; the MTP block's stay on the card"
    out = [warning("expert_cache", "the experts of the %d trunk blocks stay in host RAM (--n-cpu-moe %d, %.1f GiB%s) and an expert "
                   "cache of %d MiB (%d slots of %.2f MiB, %.1f %% of them) takes the VRAM that is left: %.1f GiB usable - %.1f GiB of weights on the card - "
                   "%.1f GiB of context and compute buffers - %.1f GiB of margin - %.2f MiB of the cache's state - %.1f MiB of its extra slots%s; host "
                   "weights %s%s. Measured in exploration, not a verdict"
                   % (len([b for b in d["bytes"]["experts_by_layer"][:d["params"].get("trunk_layers") or len(d["bytes"]["experts_by_layer"])] if b]),
                      plan["cpu_moe_layers"], (cache["host"] + cache["beyond"]) / GIB, mtp_block, cache["mib"], terms["slots"], cache["slot_bytes"] / MIB, 100 * cache["fraction"],
                      t["usable"] / GIB, t["on_card"] / GIB, t["context"] / GIB, t["margin"] / GIB, t["state"] / MIB, t["extra"] / MIB,
                      "; the CPU computes %g of the misses on %d threads" % (cache["cpu_share"], cache["threads"]) if cache["cpu_share"] else "",
                      mode, "; %s also keeps experts in the part of its compute buffers that only large ubatches use, which adds cached "
                      "experts and no VRAM here" % flavour if hip and cache["planned"] else ""), **terms)]
    if not cache["planned"]:
        out.append(warning("expert_cache_early", "the cache of this build is an early one, which the matrix never plans by itself and this start asked for: the map of its slots is looked up on the host, and "
                           "while it is on the experts of a prompt are not read from the file while the card computes (llama.cpp patch 0051 is for a start without a cache)", **terms))
    if cache["tight"]:
        out.append(warning("expert_cache_tight", "the cache asked for (%d MiB) is %d MiB over what the plan leaves with its %d MiB margin: %s"
                           % (cache["mib"], cache["mib"] - cache["free"] // MIB, t["margin"] // MIB,
                              "HIP does not spill into system memory, so a start that does not fit stops" if hip else
                              "Vulkan places what does not fit in system memory, and decode slows down"), **terms))
    if cache["over_buffer"]:
        out.append(warning("expert_cache_tight", "the cache asked for (%d MiB) is over the %d MiB that a Vulkan buffer lets it take (one bank for each expert tensor, "
                           "each at most %d MiB): the start fails with 'Requested buffer size exceeds device buffer size limit'"
                           % (cache["mib"], cache["buffer_cap_mib"], cache["buffer_limit_mib"]), **terms))
    if not hip:
        out.append(warning("expert_cache_not_measured", "no series has judged the expert cache on Vulkan, and what the plan counts was measured on llama-next-hip only; on Vulkan a 9,000 MiB cache did not "
                           "start (its banks of 4,500 MiB are over a Vulkan buffer's 4,096 MiB), a 7,000 MiB one did, and it has no lookup within the graph and "
                           "lends no compute buffer", **terms))
    return out


def _llama_row(gates: list, warnings: list, config: dict, ready: bool, engine_vram=None, cache_room=None) -> dict:
    """A llama.cpp engine's row: `_row` with no estimate of its speed, and the two keys that only these rows have: `engine_vram` (`_llama_engine_vram`, with `peak_bytes`; None when the first gate says that the
    engine does not run the model, and where that function gives none: a row refused by another gate has its figure) and `cache_room_mib` (`_llama_cache_room`)."""
    return {**_row(gates, warnings, config, None, ready, None), "engine_vram": engine_vram, "cache_room_mib": cache_room}


def evaluate_llama(flavour: str, d: dict, ctx: Context) -> dict:
    built = ctx.builds.get(flavour, False)
    if d.get("media"):
        return _llama_row([_language_model_gate(d)], _not_built_warning(flavour, ctx), {}, built)
    architecture, unchecked = _llama_architecture_gate(flavour, d.get("arch"), ctx)
    gates = [architecture] if architecture else []
    if architecture and not architecture["ok"]:  # as the other engines: a model this engine is not for gets no row of memory and no config
        return _llama_row(gates, [], {}, built)
    c, memory = ctx.costs, _llama_memory(d, ctx, flavour)
    asked_prompt = ctx.options.get("llama_prompt_cache_mib")
    prompt_mib = int(c["llama_prompt_cache_mib"]) if asked_prompt is None else int(asked_prompt)  # the pinned plan below sizes it to the RAM
    kv_bytes = _llama_kv_bytes(ctx, flavour)
    requested = ctx.options.get("max_context")
    want = _llama_cache_want(flavour, ctx)
    plan = _llama_plan(d, memory, c, kv_bytes, flavour, requested, want)
    cache = plan.get("cache")
    held = cache["ram"] if cache else None
    if not cache and ctx.options.get("llama_load_mode") == LOAD_NONE and plan["host"] and plan["dense_fits"]:  # asked for with no cache: the same memory, whichever weights are in it
        held = _llama_pinned_ram(memory, plan["host"] - memory["ram_tables"] + plan["host_context"], ctx, LOAD_NONE, asked_prompt)
    pinned = bool(held and held["mode"] == LOAD_NONE)
    ram_room, beyond = None, 0
    if pinned:  # the host weights are anonymous memory that cannot be evicted: a gate of its own, not the mapped file's room, and nothing of them comes from the disk
        gates.append(_llama_pinned_gate(held, memory, "experts" if d["moe"] else "layers with their K/V" if plan["host_context"] else "layers"))
    elif plan["host"]:
        ram = ctx.ram_available_bytes
        # the checkpoints' copies, the K/V of the layers on the host and the prompt cache (at its size: llama-server's 8 GiB unless the start asks for less) are RAM that is taken first. The
        # K/V is counted here for a model with sliding-window layers, whose context is judged; the context of any other dense model is taken as asked, and this gate judges its weights
        host_context = plan["host_context"] if memory["swa"] else 0
        room = None if ram is None else ram - c["llama_ram_left_gib"] * GIB - memory["checkpoints"] - host_context - prompt_mib * MIB
        ram_room = None if room is None else max(0, room)
        # What the RAM room does not hold of the experts and tables on the host: llama.cpp maps the file (its default) and starts, and the
        # kernel reads the pages that are not in RAM from the disk when a token needs them (DeepSeek-V4.1-Flash: 96 GiB of experts in
        # 46 GiB of room). A dense model's offloaded layers are read whole at every token: for it the RAM stays a gate.
        beyond = 0 if ram_room is None else max(0, plan["host"] - ram_room)
        ok = plan["dense_fits"] and (beyond == 0 or plan["gpu_layers"] is None)
        beyond = beyond if ok else 0
        if not plan["dense_fits"]:
            message = _llama_card_short(memory, plan)
        elif ok and beyond:
            message = ("%.1f GiB of weights stay in host memory, %.1f GiB beyond the %s of RAM available: llama.cpp maps them from the "
                       "file and the kernel reads those pages from the disk at use" % (plan["host"] / GIB, beyond / GIB, _usable_text(ram_room)))
        elif ok:
            message = "%.1f GiB of weights stay in host RAM (%s available)" % (plan["host"] / GIB, _usable_text(room))
        else:  # the prompt cache is inside the sentence, so that it still ends with "are usable": other words come after it
            context = " and %.1f GiB of context" % ((plan["max_context"] * plan["per_token"] + host_context) / GIB) if host_context else ""
            message = ("%.1f GiB of weights%s do not fit: %s of VRAM and %s of RAM%s are usable"
                       % (memory["weights"] / GIB, context, _usable_text(memory["usable"]), _usable_text(room),
                          " after its prompt cache of up to %d MiB (-cram)" % prompt_mib if prompt_mib else ""))
        if memory["checkpoints"] and plan["dense_fits"]:
            message += " (llama-server's context checkpoints, %.2f GiB of host RAM, are counted out of that RAM)" % (memory["checkpoints"] / GIB)
        if host_context and plan["dense_fits"]:
            message += " (the K/V of the layers on the host, %.2f GiB, is counted out of that RAM)" % (host_context / GIB)
        if prompt_mib and ok:
            message += " (so is its prompt cache, up to %d MiB: -cram)" % prompt_mib
        # the gate's `ram_gib` is the signed room, as it always was (negative when MemAvailable is under what the system keeps); the
        # `disk_backed` warning's is the room clamped at 0, the RAM that its beyond-RAM figure is counted against
        gates.append(gate("memory", ok, message, "resource", host_gib=_gib(plan["host"]), vram_gib=_gib(memory["usable"]), ram_gib=_gib(room),
                          prompt_cache_mib=prompt_mib, **({"checkpoints_gib": _gib(memory["checkpoints"])} if memory["checkpoints"] else {})))
    if plan.get("asked_layers"):
        gates.append(_llama_layers_gate(plan, memory))
    warnings = _hardware_warnings(ctx) + _not_built_warning(flavour, ctx) + unchecked
    kv_refused = (ctx.options.get("llama_kv_refused") or {}).get(flavour)
    if kv_refused:
        warnings.append(warning("kv_f16_only", "the K/V cache is f16 and not %s: %s" % (kv_refused, llama_engine.kv_f16_only(d)), kv_type=kv_refused))
    if cache:
        warnings += _llama_cache_warnings(plan, flavour, d)
    if plan["host"]:
        warnings.append(warning("host_weights", "%.1f GiB of weights are read from host RAM: decode speed "
                                "depends on the CPU and its memory" % (plan["host"] / GIB),
                                host_gib=_gib(plan["host"])))
    if beyond:
        warnings.append(warning("disk_backed", "%.1f GiB of those weights do not fit the %s of RAM: llama.cpp maps the file "
                                "(--no-repack, so that it makes no copy of them in RAM) and the kernel reads the missing pages from "
                                "the disk at use, which decode waits for" % (beyond / GIB, _usable_text(ram_room)),
                                beyond_gib=_gib(beyond), ram_gib=_gib(ram_room)))
    if memory["lazy_table"]:
        warnings.append(warning("lazy_table", "the %.1f GiB per-layer embedding table is read from the disk a row at a time "
                                "(llama.cpp --lazy-mode auto)" % (memory["lazy_table"] / GIB), table_gib=_gib(memory["lazy_table"])))
    if plan["limited"]:
        if plan.get("trained"):
            message = "%d tokens are wanted and %d is the most %s serves here: the model's trained length" % (requested, plan["max_context"], flavour)
        else:
            by = ("even with every expert in host RAM" if plan["cpu_moe_layers"] is not None else
                  "even with every layer in host RAM" if plan["gpu_layers"] is not None else "at -ub %d" % _llama_ubatch(plan["ubatch"]))
            message = "the context does not fit the card %s: %s" % (by, ("%d tokens at most" if plan["dense_fits"] else "not even %d tokens do") % plan["max_context"])
        warnings.append(_context_limited(message, requested, plan["max_context"], d["params"].get("max_position_embeddings")))
    # only for a model whose terms are measured (sliding-window layers: for any other the matrix's sum holds an assumed workspace of 2 GiB, and the figure would be a guess),
    # only on the engine that has the patches, and only when a tenth of the context or more is concerned
    scratch = _llama_fa_scratch(d, memory, c, plan) if memory["swa"] and flavour == "llama-vulkan" and _llama_patched(flavour, ctx) else None
    if scratch:
        if scratch["tokens"] < 0.9 * plan["max_context"]:
            warnings.append(warning("prompt_reading_slows", "prompts are read at the full rate up to about %d tokens of context: past them the F16 copy of the K/V "
                                    "that llama.cpp's attention reads (%d bytes a token) does not fit the card, and it reads them in place"
                                    % (scratch["tokens"], scratch["row_bytes"]), tokens=scratch["tokens"], scratch_mib=scratch["mib"]))
    drafting = memory["drafting"]
    if drafting["problem"]:
        named = ctx.options.get("llama_drafter")  # None when nothing was asked for: the default of a GGUF with no head is a drafter file, and no choice is made between several
        warnings.append(warning("drafter_unavailable", "%s cannot run: %s" % ("drafter %s" % named if named else "the default drafter", drafting["problem"]), drafter=named))
    config = {"max_context": plan["max_context"], "gpu_layers": plan["gpu_layers"],
              "cpu_moe_layers": plan["cpu_moe_layers"], "ubatch": plan["ubatch"],
              "drafter": drafting["drafter"], "spec": drafting["spec"],
              "draft_vocab": drafting["draft_vocab"]["path"] if drafting["draft_vocab"] else None}
    if drafting["file"] and drafting["file"]["experts"]:
        config["draft_cpu_moe"] = bool(memory["drafter_host"])
    if cache:
        config.update(moe_cache_mib=cache["mib"], load_mode=cache["mode"])
        if cache["cpu_share"]:
            config.update(moe_cache_cpu_share=cache["cpu_share"], threads=cache["threads"])
    if pinned:
        config["load_mode"] = LOAD_NONE
        prompt_mib = held["prompt_cache_mib"]  # sized to what leaves the floor of the pinned mode
    if prompt_mib != LLAMA_PROMPT_CACHE_MIB:  # a flag only when it is not llama-server's own 8 GiB
        config["prompt_cache_mib"] = prompt_mib
    draft = _llama_draft_ubatch(c, ctx.options.get("llama_draft_ubatch"))
    if d.get("arch") in LLAMA_HYBRID_KV_ARCHES and drafting["drafter"] == "mtp" and drafting["spec"] and draft != _llama_ubatch(plan["ubatch"]):
        config["draft_ubatch"] = draft  # the draft context's own micro-batch: a flag only when it is not the target's
    if beyond:
        config["no_repack"] = True  # -nr: without it llama.cpp may make a second copy of host weights in anonymous memory
        # GGML_CPU_MOE_WILLNEED=1 (the adapter, patches 0037 and 0038): the kernel is asked to read the used experts ahead, +43.7 % (u2)
        # and +45.3 % (u5) decode on DeepSeek-V4.1-Flash UD-IQ1_S, then u5 +9.9 % more with 0038; with the experts in RAM it would only
        # cost syscalls, so no row that is not disk backed has it. The patches are firemine's: a build without them has no read-ahead
        if _llama_patched(flavour, ctx):
            config["expert_readahead"] = True
    # LLAMA_UBATCH_SHORT is a patch of firemine's. Measured steps are given by the matrix where a step has a fixed cost, the copy to the card of the experts that it uses; elsewhere they are an arm for overgear to try
    steps = llama_steps((ctx.options.get("llama_steps") or {}).get(flavour), _llama_kv_bytes(ctx, flavour), config) if plan["cpu_moe_layers"] and _llama_patched(flavour, ctx) else None
    if steps:
        config["short_ubatch"] = steps
    held = _llama_engine_vram(memory, plan)
    if held:  # what a request adds to it out of the runtime reserve, where that was measured; the figures of real starts (`_llama_measured`) have it in them
        adds = c["llama_vulkan_peak_mib"] + (scratch["mib"] if scratch else 0) if flavour == "llama-vulkan" and held["from"] == "formula" else 0
        held["peak_bytes"] = adds * MIB
    return _llama_row(gates, warnings, config, built, held, _llama_cache_room(d, memory, c, flavour, plan, want))


# ---------------------------------------------------------------- image and video models (ComfyUI, stable-diffusion.cpp)

# The patches of ComfyUI-GGUF that keep every GGUF weight on its file pages (0004) and copy it to the card only through pinned
# buffers filled by pread (0005): a ComfyUI built with both has the memory gate of comfyui_staged_ram_gib. Read in the names
# that scripts/build-comfyui.sh writes to firemine-patches.txt in the ComfyUI checkout (`options["comfyui_patches"]`).
COMFYUI_STAGED_PATCHES = frozenset({"ComfyUI-GGUF-0004-mmap-home.patch", "ComfyUI-GGUF-0005-staged-host-to-device.patch"})
# The families that gate was measured on (media.py). Qwen-Image-2.1 and Wan2.2 still make anonymous fp16 copies of their text
# encoders' token_embd (about 1.2 and 2.0 GiB) and Qwen-Image dequantizes its mmproj: 0004 removed such a copy only for LTX-2.5's
# Gemma4. The other families keep the rule of every file until they are measured.
COMFYUI_STAGED_FAMILIES = frozenset({"ltx25"})


def evaluate_media(engine: str, d: dict, ctx: Context) -> dict:
    """An image or video denoiser (media.py) of a family this engine runs, with its companion files beside it. Both
    engines load one file at a time on the GPU and keep the others in RAM (ComfyUI by itself, sd-server with
    --offload-to-cpu), streaming part of a file from RAM when it does not fit."""
    built = ctx.builds.get(engine, False)
    media = d.get("media")
    if not media or media.get("engine") != engine:
        return _row([gate("media_model", False, "not an image or video model of this engine: %s"
                          % ("%s runs on %s" % (media["label"], media.get("engine")) if media else
                             "no family of firemine/media.py matches its tensors"))], [], {}, None, built, None)
    c = ctx.costs
    found = {role: info for role, info in (media.get("files") or {}).items() if info}
    gates = [gate("media_model", True, "%s (%s)" % (media["label"], media["kind"]), family=media["family"]),
             gate("media_files", not media["problems"], "; ".join(p["message"] for p in media["problems"]) or
                  "found: %s" % ", ".join(r.replace("_", " ") for r in found), problems=[p["code"] for p in media["problems"]])]
    parts = [d["bytes"]["files"]] + [info.get("bytes") or 0 for info in found.values()]
    usable = None if ctx.vram_bytes is None else ctx.vram_bytes - (
        c["vram_runtime_reserve_mib"] + ctx.desktop_reserve_mib()) * MIB
    ram = ctx.ram_available_bytes
    room = None if ram is None else ram - c["comfyui_ram_left_gib"] * GIB
    total = sum(parts)
    warnings = _hardware_warnings(ctx) + _not_built_warning(engine, ctx)
    if engine == "comfyui" and media["family"] in COMFYUI_STAGED_FAMILIES and \
            COMFYUI_STAGED_PATCHES <= (ctx.options.get("comfyui_patches") or frozenset()):
        # A ComfyUI built with ComfyUI-GGUF 0004 and 0005 holds no copy of a GGUF file: its weights stay on their file pages, which
        # the kernel may drop and the engine reads again from the disk. In RAM it needs what it holds itself (comfyui_staged_ram_gib),
        # its LoRA files and the page cache its clips were proven with (comfyui_staged_cache_gib). The VAEs and the upscaler are not
        # counted: the engine copies them into anonymous memory (load_state_dict), so the measured peak holds them, and counting
        # them again, in RAM or in the VRAM, would count them twice. A LoRA (LTX-2.5's subject LoRA, 2.06 GiB) was in neither
        # measured run, and a decision does not know which job will ask for it: it is counted whole, always. GGUF files that do not
        # fit beside them are a warning.
        gguf = d["bytes"]["files"] + sum(info.get("bytes") or 0 for info in found.values()
                                         if str(info.get("path", "")).endswith(".gguf"))
        lora = sum(info.get("bytes") or 0 for role, info in found.items() if role.endswith("lora"))
        own, cache, left = c["comfyui_staged_ram_gib"] * GIB, c["comfyui_staged_cache_gib"] * GIB, c["comfyui_ram_left_gib"] * GIB
        need = own + lora + cache + left  # the MemAvailable it needs
        fits = ram is None or need <= ram
        with_lora = " + %.1f LoRA" % (lora / GIB) if lora else ""
        if fits:
            message = ("the engine's own %.1f GiB (its VAEs and upscaler included)%s and %.1f GiB of page cache for its %.1f GiB of "
                       "GGUF files (ComfyUI-GGUF 0004 and 0005) for %s of VRAM and %s of RAM"
                       % (own / GIB, with_lora, cache / GIB, gguf / GIB, _usable_text(usable), _usable_text(room)))
        else:
            # MemAvailable is read as a start finds it, with the launcher's own engine stopped (httpd.App.decision_hardware)
            message = ("needs %.1f GiB of free RAM (%g own%s + %g file cache + %g left), %.1f GiB free: close programs holding about "
                       "%.1f GiB (the engine the launcher runs now is already counted as stopped)"
                       % (need / GIB, own / GIB, with_lora, cache / GIB, left / GIB, ram / GIB, (need - ram) / GIB))
        gates.append(gate("memory", fits, message, "resource", files_gib=_gib(total), gguf_gib=_gib(gguf), engine_ram_gib=_gib(own),
                          lora_gib=_gib(lora), cache_gib=_gib(cache), left_gib=_gib(left), vram_gib=_gib(usable), ram_gib=_gib(room),
                          free_gib=_gib(ram), need_free_gib=_gib(need)))
        beyond = 0 if usable is None or room is None else gguf + own + lora - usable - room  # GGUF bytes neither the card nor RAM holds
        if fits and beyond > 0:
            warnings.append(warning("media_file_pages", "%.1f GiB of the %.1f GiB of GGUF files do not fit in the page cache beside "
                                    "the engine: the weights that leave the card are read from the disk again, and clips are "
                                    "slower (LTX-2.5 on 2026-12-22: 155 s for a clip with a new prompt and its files in the page "
                                    "cache, 183-246 s with the page cache taken by other programs, 198-248 s with the engine's page "
                                    "cache held to 4 GiB)"
                                    % (beyond / GIB, gguf / GIB), beyond_gib=_gib(beyond), gguf_gib=_gib(gguf)))
    else:
        fits = usable is None or room is None or total <= usable + room
        gates.append(gate("memory", fits, "%.1f GiB of model files for %s of VRAM and %s of RAM"
                          % (total / GIB, _usable_text(usable), _usable_text(room)), "resource",
                          files_gib=_gib(total), vram_gib=_gib(usable), ram_gib=_gib(room)))
    tunableop = ctx.options.get("comfyui_tunableop_problem") if engine == "comfyui" else None
    if tunableop:  # ComfyuiAdapter.tunableop_problem: a family being tuned, or one whose switch is on running without its table
        warnings.append(warning(tunableop["code"], tunableop["message"]))
    largest = max(parts) + c["comfyui_workspace_mib"] * MIB
    if usable is not None and largest > usable:
        warnings.append(warning("media_offload", "the largest file and the working memory of the %s engine (%.1f GiB) exceed the "
                                "%.1f GiB of usable VRAM: part of the weights is read from RAM at every step"
                                % (engine, largest / GIB, usable / GIB), need_gib=_gib(largest), vram_gib=_gib(usable)))
    return _row(gates, warnings, {}, None, built, None)


ENGINES = {"strata": evaluate_strata, "strata-inkling": evaluate_inkling, "strata-q4": evaluate_strata_q4, "strata-nemochonk": evaluate_strata_nemochonk,
           **{name: functools.partial(evaluate_llama, name) for name in LLAMA_FLAVOURS},
           "comfyui": functools.partial(evaluate_media, "comfyui"), "sdcpp": functools.partial(evaluate_media, "sdcpp")}


# ---------------------------------------------------------------- decision

def _decide(rows: dict) -> tuple:
    eligible = [name for name, row in rows.items() if row["eligible"]]
    if not eligible:
        failed = {name: next(g for g in row["gates"] if not g["ok"]) for name, row in rows.items()}
        message = "No engine can run this model: " + "; ".join("%s: %s" % (n, g["message"]) for n, g in failed.items())
        return None, None, {"code": "no_eligible_engine", "message": message,
                            "params": {n: g["code"] for n, g in failed.items()}}
    if len(eligible) == 1:
        return eligible[0], "only-eligible", {"code": "only_eligible", "params": {"engine": eligible[0]},
                                              "message": "%s is the only engine that can run this model" % eligible[0]}
    pool = [n for n in eligible if rows[n]["runnable"]] or eligible
    if all(rows[n]["measured"] for n in pool):
        best = max(pool, key=lambda n: rows[n]["measured"]["decode_tok_s"]["median"])
        return best, "measured", {"code": "measured_faster", "params": {"engine": best},
                                  "message": "%s has the highest measured decode speed on this machine" % best}
    best = max(pool, key=lambda n: (rows[n]["estimate"] or {}).get("decode_tok_s") or 0.0)
    return best, "estimate", {"code": "estimate_faster", "params": {"engine": best},
                              "message": "%s has the highest estimated decode speed (estimate, not measured)" % best}


def _short_of_card(engine: str, row: dict) -> list:
    """The gates and the warnings by which the card's memory refuses the row or shortens its context."""
    return [each for each in row["gates"] if not each["ok"] and (each["code"] in CARD_GATES or each["code"] == "memory" and engine in LLAMA_FLAVOURS and "vram_gib" in each["params"])] + \
           [each for each in row["warnings"] if each["code"] == "context_limited" and each["params"]["limit"] != each["params"].get("trained")]


def _who_holds(ctx: Context) -> tuple:
    """(the programs that hold the most of the card, the words that name them) (`hardware.with_holders`)."""
    holders = (ctx.gpu.get("holders") or [])[:HOLDERS_SAID]
    return holders, " (the most: %s)" % ", ".join("%s %d MiB" % (each["name"], each["vram_mib"]) for each in holders) if holders else ""


def _say_what_others_hold(engine: str, row: dict, ctx: Context) -> None:
    """Where the card's memory refuses the row or shortens its context, say in the message how much of it other programs hold and which ones hold the most; `held_mib` and `holders` in its `params`. When what they did
    not use was moved off the card just before (`moved` of the card: the second look of a start, `httpd.App.start_engine`) they use it, and the message says so."""
    held = ctx.others_mib
    if held is None or held < HELD_SAID_MIB:
        return
    holders, names = _who_holds(ctx)
    moved = ctx.gpu.get("moved")
    for each in _short_of_card(engine, row):
        each["message"] += "; other programs %s %d MiB of the card%s%s" % ("use" if moved else "hold", held, names, ", and what they did not use was moved to the PC's memory" if moved else "")
        each["params"].update(held_mib=held, holders=holders)


def _with_room(engine: str, evaluator, descriptor: dict, row: dict, ctx: Context):
    """The row as it is once the kernel has moved to the PC's memory what other programs hold of the card (`movable_mib`, `hardware.with_movable`), with the warning `makes_room`, when the card's memory refuses `row` or
    shortens its context and that makes it better; else None. The start then has it moved first, and looks again (`httpd.App.start_engine`)."""
    movable = ctx.gpu.get("movable_mib")
    if not movable or ctx.others_mib is None or not _short_of_card(engine, row):
        return None
    ram = ctx.hardware.get("ram_available_mib")
    gpus = [{**each, "vram_used_mib": max(0, ctx.others_mib - movable)} if each is ctx.gpu else each for each in ctx.hardware["gpus"]]
    roomy = evaluator(descriptor, replace(ctx, hardware={**ctx.hardware, "ram_available_mib": None if ram is None else ram - movable, "gpus": gpus}))
    if [roomy["eligible"], roomy["config"].get("max_context") or 0] <= [row["eligible"], row["config"].get("max_context") or 0]:
        return None
    holders, names = _who_holds(ctx)
    roomy["warnings"].append(warning("makes_room", "other programs hold %d MiB of the card%s: the start first has what they do not use of it moved to the PC's memory, and is judged again on what is left"
                                     % (ctx.others_mib, names), held_mib=ctx.others_mib, holders=holders))
    return roomy


def evaluate(descriptor: dict, hardware: dict, builds: dict, benchdb=None, options: dict | None = None,
             engines: dict | None = None) -> dict:
    """The Decision document for one model (see docs/multi-engine.md)."""
    options = options or {}
    ctx = Context(hardware, builds, constants(options.get("constants")), options.get("gpu", 0), options)
    model = options.get("model_id") or descriptor.get("id")
    machine = hardware_key(hardware, ctx.gpu_index)
    rows = {}
    failures = options.get("calibration_failures") or {}
    for name, evaluator in (engines or ENGINES).items():
        rows[name] = evaluator(descriptor, ctx)
        roomy = _with_room(name, evaluator, descriptor, rows[name], ctx)
        if roomy is None:
            _say_what_others_hold(name, rows[name], ctx)
        else:
            rows[name] = roomy
        if name in failures and rows[name]["eligible"]:
            rows[name]["gates"].append(gate("calibration", False, "did not run when the launcher measured it: %s"
                                            % failures[name], "resource"))
            rows[name]["eligible"] = rows[name]["runnable"] = False
        record = benchdb.latest(model, name, machine, CALIBRATION_SUITE) \
            if benchdb is not None and rows[name]["eligible"] else None
        rows[name]["measured"] = benchdb_module.summarize(record) if record else None
    choice, basis, reason = _decide(rows)
    return {"model_id": model, "choice": choice, "basis": basis, "engines": rows, "reason": reason,
            "hardware_key": machine, "calibration": calibration(rows)}


def calibration(rows: dict) -> dict:
    """Engines the launcher still has to measure before it can choose between them by speed.
    One runnable engine needs no measurement: there is nothing to choose."""
    runnable = [name for name, row in rows.items() if row["runnable"]]
    pending = [name for name in runnable if not rows[name]["measured"]]
    return {"needed": len(runnable) > 1 and bool(pending), "pending": pending if len(runnable) > 1 else []}


def constants_table() -> list:
    """For documentation and the API: every constant with its unit and basis."""
    return [{"name": n, "value": v, "unit": u, "basis": b} for n, (v, u, b) in COST_CONSTANTS.items()]

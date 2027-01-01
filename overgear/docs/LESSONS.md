# How the speed was found

For a model that has to make an engine faster here. Read it whole. The commands are in [PROCEDURE.md](PROCEDURE.md), the rules of a verdict in
[RULES.md](RULES.md), the mistakes of the measurements in [PITFALLS.md](PITFALLS.md).

Every figure is copied from a source that is named beside it, which is right where the two differ. It is of the model, the engine and the pin of its
day: use it for the size of an effect, never as a baseline. Several of the patches are the answers of [exams](../exams/README.md): nothing of this
page goes into a task.

## The rules

1. **Break the step into parts**: the milliseconds, launches and bytes of a decode step and of a prompt's chunk. Most gains began with that table. The
   switches of case 7 came the other way, from a survey of the engine's own switches, tried one at a time (the phase `screen`): do both.
2. **Give each part its floor**: the bytes it must read over a bandwidth measured on this machine (`scripts/overgear machine`), its products over the
   rate that another kernel of the same card reaches. Far above its floor, the kernel is the work (case 11). At its floor no kernel helps, only fewer
   bytes do (cases 2 and 5). Below its floor the figures are wrong.
3. **Name what bounds the part**: bytes, launches and barriers, the order of the graph, a wait for the host, a disk.
4. **Look for a switch or a route that the engine already has** before you write a kernel (case 7).
5. **Write down the gain you expect before you measure**: launches or barriers removed times about 3 us, bytes removed over the measured bandwidth.
   Far above it, suspect the engine: two or three launches fewer in each of Nano's 40 blocks were worth 2 to 4 % of a step, they read +24 %, and the
   engine was broken (case 10). Near zero, ask first whether the change ran (rule 7), then where the cost went: a SILU moved into the product that
   reads it saved 80 barriers and made 80 products 3.2 us slower (llama 0025).
6. **Make the smallest change that removes the cause**, one cause a patch, and say before you measure what must stay the same bit for bit.
7. **Prove that the change ran before you explain its speed**: a count of launches, a line of the engine's log, the drafts of each request. What did
   not run reads as "no difference" or as "slower". A server [dropped `--draft`](pitfalls/settings.md#the-server-dropped---draft), and the arm looked
   like a bad drafter. Words in the `extra_argv` of a Strata arm [go to the server and not to the
   engine](pitfalls/settings.md#a-strata-arms-extra_argv-reaches-the-server-not-the-engine). Nano's `--promote` does nothing once `--expert-heat` is
   on. A port that passed its checks [had left the drafter out](../../docs/amd-rdna3.md#overgears-exams-of-the-local-brain-2026-12-09): code -37.7 %.
8. **Force a decode before you believe a speed.** Unit tests, finished requests and answers of the same length prove nothing: a kernel can be right
   and its use wrong. `scripts/overgear same` has the old and the new engine decode one given answer and compares their distributions: KL [0.77 for
   the broken engine](pitfalls/answers.md#a-faster-engine-variant-read-24--and-did-not-compute-the-model) of rule 5, 0.003 between two runs of a good
   one, which is the floor of the comparison. (It is for strata-nemochonk; for another engine, the exactness probe or the numerics.) Where a change
   promises the same bits, compare bits: a [test model](../exams/README.md#the-second-set) with random weights and one step left out stays within an
   NMSE of 2e-7, where its test allows 1e-4. All this says that the new engine is as the old one, not that either is right: the numerics against
   llama.cpp come before an adoption.
9. **Compare every prediction with its measurement**, not only the gain: the memory, the context, the drafts (below, two that nobody compared).
10. **Judge on prompts that the engine has not seen, old and new back to back**, by a rule written before the first series. The rule must hold the
    difference between two starts of one engine, not only between two requests.
11. **Profile again after each gain**: the bound moves. When Nano's CPU read prompts twice as fast, a second profile said that the card now took 710
    of a chunk's 820 ms: case 11 came from it.
12. **Write the wrong turns down with their figures**: the next model repeats what is not written.

| What the profile shows | What it was | Case |
|---|---|---|
| experts computed on the CPU while the card has room | the memory plan, not a kernel | 1 |
| a draft step that mostly reads the LM head | the draft multiplies by the whole vocabulary | 2 |
| hundreds of small operations, the weights read far below the bandwidth | launches and barriers | 3, 6 |
| independent operations that wait for each other, a fusion that does not fire | the order of the nodes in the graph | 4 |
| a product that reads more bytes than the file holds | the weights are expanded at the load | 5 |
| the card waits for experts that it does not hold | the split between the CPU and PCIe | 7 |
| decode is fine, the first token of a turn takes many seconds | a conversation read again | 8 |
| the CPU idle, the disk far below its speed, a few tokens a second | page faults, one a thread | 9 |
| CPU kernels that take most of a prompt's chunk | instructions narrower than the CPU's | 10 |
| one kernel at a tenth of the rate of another on the same card | the matrix units are not used | 11 |

## Two predictions that nobody compared

Both on 2026-12-21, found by hand, in files that the campaign already had.

- **Drafts missing from a baseline.** The rule says that drafts are always on. The model had no MTP head, its DFlash2 drafter was on the disk and in
  the list of the phase `drafters`, and the baseline ran with no drafts: 40.7 tok/s where the same start with the drafter gives 90.1
  ([measured](../../docs/multi-engine.md#dflash2-drafter)). A gain over that baseline is a gain over the wrong engine.
- **A context sized four times too large.** The launcher counted a K/V row for each token in all 52 layers, and the header of the model says that 39
  of them look at a sliding window only: four times the rows, 14,976 bytes a token where 4,766 were measured with the buffers. The model got 262,144
  tokens of the 1,048,576 that fit.

After every arm put what was planned beside what was measured. A plan that is wrong by more than its margin is a finding, in either direction.

## The cases

### 1. The whole model on the card

Qwen3.6-35B-A3B decoded 139.7 tok/s on HIP with the experts of 4 layers on the CPU. **First the bound**: 365 tok/s without drafts at the card's
bandwidth, about 490 with them, so four times the speed was out of reach. **Cause**: the plan was 713 MiB over what the launcher allowed: it kept VRAM
for a desktop and counted a tensor that llama.cpp keeps in host memory. **Gain**: every expert on the card, 1.25 times; then Vulkan in place of HIP,
1.2 times. **Wrong turns**: an expert cache gave +12 % in the VRAM of the whole model, which gives +47 %; n-gram drafts reached 703 tok/s on a
repeated request and nothing, or a loss, on new ones. [Source](../../docs/amd-rdna3.md#what-speeds-up-qwen36-35b-a3b)

### 2. A draft that reads the whole LM head

Three draft steps took 2.07 of a pass's 11.84 ms, and 1.45 of those read the 417 MB LM head three times: 863 GB/s of the 916 that the card gives, a
part at its floor. **Cause**: a draft needs one likely token and multiplied by all 248,320; the target checks every draft against the whole vocabulary
anyway. **Change**: the draft uses a copy of the rows of 65,536 listed tokens (llama 0001). **Gain**: 263.1 to 280.5 tok/s, on new edits 273.6 to
305.5. **Wrong turn**: the first N ids as the list: 11 % of an Italian story's tokens were above id 160,000. The list starts from the model's own
answers, and its size is measured for each model. [Source](../../docs/amd-rdna3.md#writing-the-kernels-2026-10-29)

### 3. A window made of small dispatches

The verification of 4 tokens had 1,653 dispatches: 5.90 ms of weight reads and 3.03 ms in 680 small operations of about 4.5 us. **Cause**: a kernel
costs about 3 us however little it reads, and a barrier costs more than its dispatch. **Change**: neighbours that one shader can compute become one
dispatch (llama 0002 to 0006; 0009 to 0034 for Qwen4). **Gain**: 280.5 to 298.3 tok/s; for Qwen4 +5 %, +8 %, and a third round of only +2 to +3 %
although it took 198 dispatches away. **Exact**: the fused shader keeps the expressions and the order of the sums, and leaves every shape that it was
not written for to the old path. **Wrong turn**: a matcher that accepts too much. Ask of each: what if an operand is one of the nodes I remove, a
permuted view, a batch, a weight too large for one binding, or an empty node stands between two (0018, 0019, 0026, 0027)? Sources: [the
kernels](../../docs/amd-rdna3.md#writing-the-kernels-2026-10-29), [Qwen4's rounds](../../docs/amd-rdna3.md#vulkan-decode-fusions-patches-0009-to-0034)

### 4. The order of the graph

Fusions did not fire on nodes made for them, and independent operations ran one after the other. **Cause**: the Vulkan backend packs nodes into stages
in the order of the graph, looks only 20 nodes ahead, and puts a barrier between two stages. **Change**: the builder puts the shared expert between
the router and the routed experts: no dispatch less, 1,383 to 1,302 barriers (0022). **Lesson**: when a fusion does not fire, print the order of the
nodes before you touch the matcher. Such a patch changes no arithmetic but acts on every backend: a reshape of 0032 let another fusion fire on HIP,
whose long answers changed. When answers differ, first find which fusion fired. Source: the messages of these patches in `scripts/llama-patches`.

### 5. Weights expanded to a wider type

Of 14.25 ms a token of Inkling 2 Mini, 6.2 were the three phases that multiply by Q8_0 matrices; the card was busy and at its power cap. **Cause**:
the HIP backend expanded them to BF16 at the load. **Change**: they stay 8-bit in a layout for this card (strata 0002), 5,766 to 4,125 MB read a
token. **Gain**: 77.1 to 90.5 tok/s with the drafter off. With the drafter on only +0.8 %, and prompts 1.1 to 3.6 % slower.
[Source](../../docs/amd-rdna3.md#patch-0002-q8_0-dense-matrices-kept-8-bit-on-hip)

### 6. Idle time between launches

The same engine: 934 kernels a token, about 3.4 us of idle between two that depend on each other. **How it was found**: a tracer that lists every
kernel with its start and end (`engines/strata/bench/ktrace`). **Change**: joined launches, 742 a token (strata 0003). **Gain**: +11.2 %, +44 % after
32,768 tokens, same bits. [Source](../../docs/amd-rdna3.md#patch-0003-fewer-launches-and-a-pipelined-split-kv-attention-2026-11-25)

### 7. A switch that was already there

- [The queue](../../docs/amd-rdna3.md#second-round-the-vulkan-queue-the-draft-kv-a-smaller-file): `GGML_VK_ALLOW_GRAPHICS_QUEUE=1` gave
  Qwen3.6-35B-A3B +17.5 % and cost Qwen3.8-27B 1 %. A switch is measured for each model.
- [Missed experts](../../docs/amd-rdna3.md#the-pcie-share-of-missed-experts): the engine sent 0.55 of them over PCIe, and on this CPU an expert costs
  less to compute than to copy. 0.1: 90.0 and 87.3 to 103.0 and 101.2 tok/s.
- [Exact switches](../../docs/amd-rdna3.md#exact-switches-second-round): bits first, then old, new, new, old. The rule had left out the spread between
  two starts: mended, one switch went from "faster" to "no difference".
- [The router](../../docs/amd-rdna3.md#the-q8s-launches-found-by-overgears-brain-2026-12-14), the local brain's find: `STRATA_ROUTE_WIN` launches it
  once a layer and not once a token: 46.2 to 40.2 kernels, prose +4.5 %.
- [A wrong turn](../../docs/amd-rdna3.md#strata_rdna23-on-the-rx-7900-xtx-slower-and-not-exact-not-adopted-2026-12-15): `STRATA_RDNA23`, tuned for a
  card of 20 GB, was 9 to 28 % slower here and failed the numerics.

### 8. A prompt that is read again

Two conversations that took turns waited 15.1 to 19.7 s for the first token of a turn; no decode profile shows it. One session alone reused 98 to 99 %
of its prompt; what was lost was a conversation that another had pushed out. **Change**: it is parked in host memory and put back (strata 0004).
**Gain**: the load 154.0 to about 53 s, first tokens 0.41 to 0.80 s. **Proof**: all 67 answers were byte-identical to the same conversation alone.
**Wrong turn avoided**: more slots (231 s against 113.8). [Source](../../docs/amd-rdna3.md#the-conversation-cache-patch-0004-2026-11-28)

### 9. Experts on a disk

DeepSeek-V4.1-Flash has 95.8 GiB of experts on the host and 55 GiB of page cache: 3.3 to 3.8 tok/s, the CPU 96 % idle, the disk at 127 MB/s of the 467
it can give. **Cause**: page faults, a few pages at a time and one in flight for each thread. **Change**: the kernel is asked for all the experts of a
batch before the threads touch them (llama 0037). **Gain**: prose +43.7 %, code +45.3 %. **Is my code on the path?** Not for a prompt of 32 tokens or
more: the card takes those products and the hint never sees them.
[Source](../../docs/amd-rdna3.md#deepseek-v41-flash-ud-iq1_s-experts-read-ahead-from-the-sata-disk-2026-12-16)

### 10. Decode with a part of the experts in RAM

**Prompts.** The CPU computed three of Mistral 5 Nano's experts in four, with AVX2 kernels on a CPU that has AVX-512. AVX-512 with BF16
(strata-nemochonk 0002): the coding prompts read at 564 to 1,064 tok/s and decoded 4.2 % faster. **Decode.** A step of code took 24 ms: 3.6 in drafts,
9 waiting for the CPU's experts, 7.5 for the card, 1.7 in the head. One answer for each part (0003): a draft vocabulary, a cache that keeps the
experts used most, the VRAM that the context does not fill yet, drafts that stop when the drafter is unsure, joined launches. Prose +19.6 %, code
+35.2 %. **The worst wrong turn**: a state of that patch read prose 24 % faster. It had lost the output of the model's 8 attention blocks, and every
unit test passed. Answers that ended early gave it away; a break that keeps their length would have passed (rule 8). **When to stop**: a perfect cache
would save 12 % of the memory traffic: compute the best possible result before the work.
[Source](../../docs/amd-rdna3.md#nano-faster-with-experts-in-ram-the-cards-share-and-the-cpus-2026-12-19), and the headers of the two patches in
`scripts/strata-nemochonk-patches`

### 11. Prompts that do not use the matrix units

**How it was found**: by comparing the kernels of one engine. The experts ran at 8 TFLOP/s and the attention at 2.4, where the trunk's products
reached 76 on the same card; nothing said "slow", the ratio did. **Change**: both on the matrix units of RDNA3 (strata-nemochonk 0005). **Gain**:
experts 10.57 to 2.58 ms a layer, attention 14.4 to 2.1; the coding prompts read +83.7 %. **The honest part**: the new side also read in chunks of
2,048 tokens and the old in 1,024, so the chunk's own share (+7 to +9 %) was measured apart.
[Source](../../docs/amd-rdna3.md#nano-faster-with-experts-in-ram-the-cards-share-and-the-cpus-2026-12-19)

### 12. What drafts and prompts do that a single token does not

**Drafts**: with 5 drafts a step checks 6 tokens. Nodes timed by columns showed that Q6_K left the integer kernel at 3 (llama 0045), and that 209
small norms read their row in 26 trips to memory where 2 do (0044). **Gain**: prose +19.4 %, code +8.5 %. **Prompts**: attention dequantized each K/V
cell again for every 16 rows; once a node (0039 to 0041, two of them upstream's) reads prompts 13.6 to 21.6 % faster and takes memory, so it has a
limit. **Left out**: 0042, faster, but farther from the reference: when a set fails its numerics, measure it without the likeliest cause.
[Source](../../docs/amd-rdna3.md#llamacpp-patches-0043-to-0045-steps-with-drafts-on-the-rx-7900-xtx-2026-12-22)

## Figures that were false

| The figure | What was wrong with it |
|---|---|
| a RAM mode 9.5 % slower on code | a repeated prompt: on ten new ones it was 15.7 to 20.0 % faster ([entry](pitfalls/measuring.md#frozen-prompts-flatter-code-by-about-25-)) |
| a prompt speed of about 30 tok/s | a cache hit: one token was read ([entry](pitfalls/measuring.md#a-repeated-prompt-hits-the-engines-prompt-cache)) |
| 13.2 tok/s for the model of case 9 | a calibration that asks one prompt four times: by the third nothing is read from the disk |
| the first arm 10 to 13 % slower than its twin | the model's file was not in the page cache ([entry](pitfalls/measuring.md#the-first-arm-of-a-series-ran-10-to-13--slower)) |
| a setting that costs a fifth of the speed | the profile's logger was on, and `=0` turns it on too ([entry](pitfalls/measuring.md#the-loggers-slow-decode-by-a-fifth)) |
| +5.9 % for a switch on a long prompt | the driver had paused the GPU in both old arms: +0.9 % without them ([entry](pitfalls/machine.md#kfd-pauses-mistaken-for-noise-or-for-the-setting)) |
| a decode step that waits 80 ms for the card | a prompt's time counted in the step ([entry](pitfalls/measuring.md#a-prompts-time-counted-in-a-decode-step)) |

A faster path can be unsafe: [one](../../docs/optimizations.md#6-a-fast-path-that-was-not-safe) read fresh prompts 10 to 15 %
faster and aborted in 3 of 6 reads of 296,635 tokens. And a check can be broken: when [every attempt fails in the same
place](pitfalls/code-jobs.md#a-check-that-no-variant-can-pass-burned-three-attempts-and-a-ktrace-build-that-needed-rocm_path), run it on the unchanged
base before you blame the change.

## Where not to look again

What was ruled out [on Strata](../../docs/optimizations.md#ruled-out-on-strata) and [on
llama.cpp](../../docs/optimizations.md#ruled-out-on-llamacpp), and [what carries over](../../docs/optimizations.md#5-universal-or-model-specific)
to a new model. A row there is a reason to skip an idea on the same engine and the same kind of model, not on another one.

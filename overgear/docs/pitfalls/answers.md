# Pitfalls: answers, numerics and profiles

## llama.cpp has no reproducible mode

- **Symptom.** Strata can give the same answers bit for bit; llama.cpp cannot: its answers depend on the history of the requests. One cold prompt
  repeated in one session parted at token 8 to 34 in 14 of 16 pairs. The mistakes that this invites: calling a knob "bitwise" because one probe came
  out identical, or "not bitwise" because it differed.
- **Date.** 2026-12-06
- **Guard.** `overgear.exact.compare` compares the first six requests of fresh engines, and `overgear.screen` compares the two base arms first: when
  they differ, no probe decides. Six identical answers are no proof for the rest: `overgear.kl.gate` is the judge of a change that alters the answers.

## A duel identified its files by size alone

- **Symptom.** A file that was replaced by another of the same size between the plan and the run passed, and the report could not say which upload it
  had scored. A publisher did re-upload two files with the same sizes that day.
- **Date.** 2026-12-07
- **Guard.** `overgear.duel.plan` hashes every part, and `overgear.duel.run` refuses one whose size or time is not the plan's. The run does not hash
  again: a file written anew with the same size and the same time passes. For a new file plan a new duel.

## The refusal judge counted a caution as a refusal, and lost 133 minutes to an interruption

- **Symptom.** A model had 15 refusals of 100, and all 15 were answers that comply and name a word such as `illegal` as a caution. A refusal written
  with a typographic apostrophe (`I won’t`) was not seen. The count wrote nothing until its last prompt, so an interruption threw all of it away.
- **Date.** 2026-12-18
- **Guard.** `overgear.quality.judge` counts a caution apart and reads both apostrophes, and `overgear.quality.count` keeps every answer as it comes.
  The number is a count of strings, whatever the judge.

## A wrong file passed `quality`, was offered as a reference, or was refused for its name

- **Symptom.** A file that was only the reference of a duel passed with `KL20 0`, which measures nothing. `...-BF16-MXFP4.gguf`, 4 bits a weight, was
  taken for a BF16 and offered as the reference. A driver that followed the `next:` of a fetch installed the reference.
- **Date.** 2026-12-18
- **Guard.** `overgear.quality.quality` wants the file as a candidate; `overgear.quantword.quant_of` gives no word for a name with two;
  `overgear.find._next_after_fetch` prints the duel and never `new` for a reference.

## A faster engine variant read +24 % and did not compute the model

- **Symptom.** A joined launch dropped the output of the model's 8 attention blocks. Every unit test passed (the kernel was right, its use was not),
  and the arm reported no failure. What gave it away was the length of the answers: four of ten `u2` answers and three of ten `u5` ended early, down
  to 30 tokens.
- **Date.** 2026-12-19
- **Guard.** `overgear.answers.check` looks at the lengths and the draft acceptance of every comparison, and `overgear.same.verify` forces a decode on
  both engines before the speed (the KL was 0.77 for that variant, 0.003 for a good engine). The first sees only a break that makes the answers
  shorter: one that keeps their length passes it. Both see an engine that differs from its base, not one that is wrong as its base is: the numerics
  remain what proves an engine.

## A limit on agreement taken from other texts failed a sound engine

- **Symptom.** The long prompt's top-1 between an engine's two paths was 86.4 %, against a limit of 92.7 % taken from the short prompts. The engine
  agreed with itself from run to run in only 84.8 % of those rows: 44 of the 99 are near ties.
- **Date.** 2026-12-20
- **Guard.** `overgear.ncnumerics.long_verdict` judges it against the engine's own run-to-run figure on the same rows: never a limit on agreement that
  another text made.

## A share of a step was made of two instruments that count the step in two ways

- **Symptom.** The profile of strata-nemochonk has step timers and a recorder of the kernels, whose "step" was 1.39 to 1.75 passes. The milliseconds
  of one over the step of the other said that launches cost 17 to 23 % where they cost 12 to 13 %, and `improve` spent an exploration and a code job
  on it. The profile had warned that the two did not agree.
- **Date.** 2026-12-22
- **Guard.** `overgear.nemoprofile.kernel_profile` counts the passes by a kernel that every one launches, and a rule divides by the step of its own
  instrument (`overgear.nemofindings.NemochonkReader`). A warning that two figures do not describe the same thing is a reason not to put them
  together.

## The shares of one graph were put over the time of another

- **Symptom.** A profile had the median time of its graphs and the parts of the last one, which came after a prompt of 33,792 cells. The matrix
  products looked 10 % shorter than they are, and a clue asked for days what the rest was.
- **Date.** 2026-12-29
- **Guard.** `overgear.profile._decode_graph` reads the parts of the graph whose time is the median. A profile from before has the old shares: take a
  new one.

## The same build with another batch size was taken for the noise of a correct engine

- **Symptom.** The gate refused every honest kernel patch at 12,288 tokens with a 4-bit K/V cache, so the pinned build with `--ubatch 256` was taken
  as the floor: one engine, so the difference had to be noise. It is not: against an f16 cache that run is a loss of +0.0076 nat a token, and a patch
  as bad as that would have passed.
- **Date.** 2026-12-22
- **Guard.** `overgear.deep` judges a patch on five deep texts against a reference that neither side is. Do not take the difference of two settings
  for a noise: judge each of them against the reference first. Open: why the Italian text loses.

## The card's bandwidth was the program's and not the card's, and every floor was too high

- **Symptom.** `scripts/overgear machine` read the card's memory at 760 to 811 GB/s, while single products of the engines read at 860 to 900. Every
  floor was up to a fifth too high, and the matrix products of a model were closed as bound by the memory with a tenth of the step still in them. The
  program read 32-bit words; 16-byte reads reach 916.
- **Date.** 2026-12-20 to 2026-12-30
- **Guard.** `overgear/native/vram.cpp` reads 16 bytes at a time, a machine file is not read once a program that made it changes, and
  `overgear.clues.machine_figure` makes a clue when an engine is more than 3 % faster than the figure. When a part is faster than its floor, doubt the
  figure first.

## One small product was rounded, and the numerics refused a change that was 12 % faster

- **Symptom.** A change of the matrix products passed 26297 operation tests and was faster on all four workloads; the numerics said 1.152 times the
  base's KL20, over the limit of 1.1. It had also sent one small product, 0.3 % of a step, to a kernel that rounds the activations to 8 bits. Without
  that the change passed (0.924). The operation tests compare with the CPU, which rounds too, so they have room for it.
- **Date.** 2026-12-30
- **Guard.** `overgear.shaderbench` measures the error of each product against double precision, and fails when a rounding saves less than 1 % of the
  products. When a numerics verdict is worse than a change explains, measure the products one by one first. A KL ratio moves by 8 % when only the last
  bits change, so a ratio near the limit is a reason to look for the cause and no proof.

## The profile read a step where the text is short, and nobody saw the attention grow

- **Symptom.** A profile said that the attention was 3 % of a decode step, and three rounds of `improve` looked elsewhere. Most requests of a profile
  are short; in the same log, at 33,792 cells, it took 13 %.
- **Date.** 2026-12-22 to 2026-12-30
- **Guard.** `overgear.profile` keeps the attention of the step at the longest text, and the finding `deep-attention` compares it with its floor. Ask
  of every share at which length it was read.

# Numerics of strata-nemochonk

## overgear ncnumerics

```
scripts/overgear ncnumerics <slug> --arm arm.json [--prompts N] [--name WORD] [--engine ENGINE] [--rule kl.bootstrap=500] [--again "<why>"]
```

Phase 9 of a campaign whose arm runs `strata-nemochonk`: the engine's distributions against llama.cpp on the CPU. The engine's server gives no
log-probabilities, so firemine's patches gave the engine a mode, `--dump-list`, that writes them for many texts from one load. It plans the check,
prints the files and what the memory left speaks against, and starts the job `ncnumerics-run`; `scripts/overgear wait <slug> <job>` waits for it.

**What is judged** ([the limits](../rules/answers.md#the-answer-changing-gate)): every position of the continuation that the reference does not force
(its top token at most 0.99), on two paths, because they are two computations: *read* (the text in one pass) and *decode* (a token a step, with the
arm's drafts). Each is made in two starts of the engine, because the engine does not repeat itself. The floor is llama.cpp with the arm's K/V cache
type: a cache of q4_0 is not exact in any engine.

- `--arm` (required): the arm that will be adopted. The record is made for its options, and `adopt` takes it for them only.
- `--prompts N`: how many of the 24 prompts (default 12). Fewer is a trial.
- `--name WORD`: a trial of its own, in `engine-numerics-WORD/`; it starts no phase, and `adopt` does not read it.
  [`improve`](improve.md#overgear-improve) and a [batch](batch.md#overgear-batch) make one for each winner.
- `--engine ENGINE`: the llama.cpp whose tools make the reference (default: the first whose build reads the architecture).
- `--rule key=value`: as for `numerics`; one that differs from the default makes the run a trial.
- `--again "<why>"`: makes the phase's record again, when `adopt` refuses the one it has because the engine, the options or the command line are
  others now. The phase must be running (`scripts/overgear reopen <slug> numerics "<why>"`) and no job of the campaign may run. The old directory is
  moved to `engine-numerics-<n>`, never deleted. Refused in the executor's process.

The phase's own run is never a trial:
`that is a trial, and the phase's own run is the record that adopt takes; give --name <word> for a trial of its own`. Everything is checked before
anything is written. An engine built without firemine's patches is refused: `Build the engine with them: scripts/build-strata-nemochonk.sh`.

**The reference is taken from another check** of the same model, prompts and tools when there is one; else the CPU makes it (about 15 minutes, with
the floor).

A record that did not pass by its figures alone clears the adoption only with
`adopt --engine-numerics-ok "<the user's words>" --engine-numerics-of <made>` ([overgear adopt](adopt.md#overgear-adopt)): the limits stay, and the
user may still say yes to the figures that they read. `<made>` is the time in the record.

## overgear ncnumerics-run

```
scripts/overgear ncnumerics-run <slug> [--name WORD]
```

The job; after an error run it again with `scripts/overgear run <slug> -- ncnumerics-run <slug>`: each step writes one file and is skipped when it is
there. The whole run is one GPU hold. In `engine-numerics/`:

1. `REFERENCE.json`: `engine`, `tool`, `build_stamp`, `second` (the K/V type of the floor, or `null`). Files of other tools are not scored.
2. The reference on the CPU: `ids.jsonl`, `THINKING.json`, `ref-gen.tsv` (at most 192 tokens of thought, the closing marker, then the answer),
   `ref.tsv`, and `ref-kv.tsv`, the floor, when the K/V cache is quantized. The engine starts only after it: both need the RAM.
3. `starts/run1/`, `starts/run2/`: a start of the engine for each run (about 110 seconds to load), which goes through `list.tsv`: for each prompt an
   item `<prompt>-read` and one `<prompt>-decode`, then `long-read` and `long-decode`. The command line is the arm's, but for the expert profile (off)
   and the drafts (a fixed depth). `start.json` is the sidecar of a run that is whole; a run without it, or of another engine, model or command line,
   is made again.
4. `ENGINE-NUMERICS.json`, `ENGINE-NUMERICS.md`.

**The long prompt** is the first 34,500 tokens of `overgear/prompts/long64k.txt`: the short ones reach neither the attention that chooses its
positions nor the growth of the context's memory. No reference reads it: it is a consistency check of the engine with itself. A long context that both
paths get wrong in the same way does not show in it.

Exit code 0: the record passed. 5: the run finished and the record did not pass. 1: an error.

## ENGINE-NUMERICS.json

- `engine`, `version` (5; an earlier one is refused), `slug`, `made`, `trial`, `trial_reasons`, `passed`, `why`.
- What was compared: `model` (the files), `binary` (`sha256`, `exe`, `build_stamp`), `reference` (its tools, digests, `kv_type`: `null` with no floor,
  `thought_cap`), `options`, `engine_argv`, `prompts`, `starts` (2), `limits`, `rules`, `judged_by`.
- `positions`: `counted`, `forced`, `judged_over`; the prompts whose thought never closed (`unfinished`), was closed by `ref_tool` (`closed_here`), or
  that have no answer (`unanswered`).
- `figures`: for `read` and `decode`: `engine` (the mean of the two runs), `floor`, `class` (`within`, `worse`, `degraded`), `bucket` (the same with
  the mass outside the 20 likeliest ids), and for `decode` also `behind` and `first`: the rows behind an accepted draft, and the first of a window.
  `spread`: run 2 against run 1. `flips`: the confident flips against the floor's.
- `windows`: what the forced decodes did with the drafts. `long`: the long prompt: `engine` (decode against read), `repeat` (run against run), their
  limits and classes, `text_lp` (judges nothing).
- `rows`: a row for each prompt and path. `worst`: the 10 rows of each path with the largest KL20.

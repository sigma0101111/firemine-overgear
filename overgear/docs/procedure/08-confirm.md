# 8. confirm

What it does: makes an A-B-B-A series of two arms, the old one and the new one, with a fresh engine for each of the four runs (`A1 B1 B2 A2`), freezes
the rules at the first arm, runs it as a job, and judges each workload with the verdict rule. GPU. One `confirm` tries one change; the phase stays
open until you decide, so you may run several in a row, each with a new series name.

**Before the command (Claude).** Write the two arms as JSON files in the campaign's own directory, never in the repository
([Arm files](../reference/arms.md#arm-files)). The old arm is the baseline's winner: copy its object from `series/baseline/SERIES.json` (`arms`),
remove `workloads`, and rename it. The new arm is the same with one change. Both keep `max_context` at Z:

```bash
mkdir -p ~/.cache/firemine/overgear/<slug>/arms-input
cat > ~/.cache/firemine/overgear/<slug>/arms-input/A.json <<'EOF'
{"name": "base", "model_id": "<id>", "engine": "llama-vulkan", "options": {"max_context": 131072}}
EOF
cat > ~/.cache/firemine/overgear/<slug>/arms-input/B.json <<'EOF'
{"name": "kvf16", "model_id": "<id>", "engine": "llama-vulkan", "options": {"max_context": 131072}, "config_patch": {"llama": {"llama-vulkan": {"kv_type": "f16"}}}}
EOF
```

The K/V type of an arm is its `config_patch`: `-ctk` and `-ctv` in `extra_argv` are refused, because the launcher plans the memory for the configured
type.

**Command.**

```bash
scripts/overgear confirm <slug> <sid> --old ~/.cache/firemine/overgear/<slug>/arms-input/A.json --new ~/.cache/firemine/overgear/<slug>/arms-input/B.json --workloads w1,u2,u5
scripts/overgear wait <slug> <job>
```

`confirm` starts its own job: never put it inside `run`. `--target u2=100` adds a target in tok/s. Use the workloads that `next` prints, and do not
choose others from what the change should help:

- `u2` and `u5`, prose and code that the engine has not seen, are the judges: `confirm` refuses a set without them (`--without-primary "<why>"` is for
  a drafter that only code shows);
- `w4`, the long prompt, when the context holds it (98,304 tokens or more): a `slower` there is a loss that counts;
- `w1`, the prompt that the launcher's calibration asks: `adopt` holds the calibration to it.

**Expected output.** `created series s2: abba, order base1 kvf161 kvf162 base2` and the job's lines at once; at the end of the job the verdicts (the
campaign `gemma-4-e4b-it-q8-0`, K/V `q4_0` against `f16`):

```text
series s2 finished: ~/.cache/firemine/overgear/gemma-4-e4b-it-q8-0/series/s2/RESULT.md
compare 1: old base1+base2, new kvf161+kvf162
  u2: faster (new minus old +4.09 tok/s = +3.6 %; arm gap old 0.42, new 0.04)
  u5: faster (new minus old +3.97 tok/s = +3.5 %; arm gap old 0.21, new 0.07)
next: scripts/overgear decide gemma-4-e4b-it-q8-0 confirm "<what you decided>"
```

The same configuration under two names (an A/A) read -0.2 % to -0.0 %, `no difference measured` on every workload: that is what noise looks like.
`RESULT.md` has the medians, ranges and worst runs of each arm, the Machine table and the Prompt reading section, which [phase 5](05-baseline.md) says
how to read.

**Checks.**

1. **One change.** The `starting` line of the new arm differs from the old one's by the change and by nothing else.
2. **One word for each workload:**
   - `faster`: every new arm median is above every old arm median, and the pooled difference is larger than the old arm gap, larger than the new arm
     gap, and more than 3 % of the old value.
   - `slower`: the same, the other way round.
   - `no difference measured`: anything else. It is not a gain. Never call it one, and never write "a little faster".
   - `not evaluated (<why>)`: an arm failed, was disturbed twice, was `not all on the card, which had room for it` (the clue `off-card` says what to
     correct), or has no timed run. Make a new `confirm` with a new series name once the cause is gone.

   **A `not evaluated` that says `N of M answers ended before the token limit more often in <arm> than in <arm> ...`, or
   `the share of drafts accepted moved ...`, is no speed problem**: the engine may not compute the model any more (on 2026-12-19 a variant that
   dropped the output of eight attention blocks read +24 % and passed every unit test of its kernel). The next step is the arm's numerics (`numerics`,
   or `ncnumerics` for strata-nemochonk), never a new series ([The verdict](../rules/series.md#the-verdict)).
3. **A target** is no verdict: `reached` means that every new arm median is at or above it.
4. **The decision rule.** Keep the change only when the verdict is `faster` on a primary workload (`u2` or `u5`) or on a prompt reading (`w4.read`,
   `cc.read`: the wait before the first token), and nothing else that was compared is `slower`. `faster` on `w5` alone is the frozen prompt flattering
   the change: not adopted. `adopt` applies the same rule. A `faster` is about speed only: a change that alters the answers must pass phase 9 first.
5. **The worst runs and the Machine table**, as in phase 5. A slowdown that you cannot explain is reported, not dismissed. That the old arm that ran
   first is a little faster than the one that ran last is normal
   ([why](../pitfalls/measuring.md#the-old-arm-that-runs-last-drifts-below-the-one-that-runs-first)).
6. **The exit code** is 0 when every verdict is evaluated and no arm failed or was disturbed, 3 otherwise.

**Write in PIANO.md.** Under `## confirm`: for each series the change, the workloads, the verdict words with the numbers (medians, gaps, worst),
whether a target was reached, and adopt or not. Then close the phase once you have decided which configuration wins:

```bash
scripts/overgear decide <slug> confirm "s2 K/V f16 faster on u2 and u5 (+3.5 to +3.6 %): it changes the answers, so it goes to phase 9; s1 -ub 256 and s3 K/V q8_0 no difference measured"
```

**If it fails.** At the command, the message names the field or the option that is wrong; correct the arm file or the option and run it again. The
ones that need more:

- `names workloads [...], --workloads says [...]: give them in one place`: remove `workloads` from the arm file.
- `arm '<name>': <word> is refused: <why>`: a flag or a variable that would break the campaign's model, context or device: take it out
  ([Arm files](../reference/arms.md#arm-files) has the list).
- `extra_argv reaches the Strata server, not the engine`, `<KEY> is set by the <engine> adapter`: put it in `config_patch`, as the message says.
- `config_patch key '<path>' is refused: <why>`: patch only `kv_type`, `extra_args` or `env` of the arm's own engine section.
- `series '<sid>' exists`: use another name. `no usable registered model '<id>'`: take the id from `intake.json` (`model.id`).
- `<engine> cannot run <id>: <why>`: the launcher cannot start the arm with these options: change the arm.

In the job, the failures of [phase 5](05-baseline.md), and these:

- `context: options max_context is <N>, the campaign's context is <Z>`: put `"max_context": Z` in `options`; make a new series.
- `quantization: ...`, `model: the arm would run <file>`: the arm's `model_id` names another file: use the campaign's.
- `files: <path> changed since intake`: the campaign's numbers belong to another file. Tell the user, and make a new campaign for the file as it is.
  `the model files are not recorded`: run `intake`.
- `already has a result`, `series <sid> already started`: `scripts/overgear run <slug> -- series resume <slug> <sid>`.
- `rules changed after the first arm: frozen <a>, now <b>`: put `RULES.json` back as it was (`sha256sum` gives `<a>`), or make a new series.
  `unknown rules key <key>`: the series has not started: correct the `--rule` or the file
  ([RULES.json](../reference/dossier.md#rulesjson-and-ruleslock)).
- `workloads: <file> differs from SHA256SUMS`: a frozen prompt changed: `git status overgear/prompts`. Never edit a prompt; ask the user before
  discarding a change.

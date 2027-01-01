# Rules: the series and the verdict

## The series

- **Old and new back to back, in the order old, new, new, old.** An `abba` series takes exactly two arms and runs `A1`, `B1`, `B2`, `A2`, each a fresh
  engine with a copy of its spec.
  - Enforced by: `overgear.series.create`
- **The rules are frozen before the first arm, and what differs from the defaults is logged.** `RULES.json` (the defaults and the `--rule`s) is
  checked for typos, missing keys and wrong values, and its SHA-256 goes to `RULES.lock`. The differences go to `DIARIO.md`, `RESULT.md` and
  `RESULT.json` (`rules_differ`). The file is hashed again before every arm and before the verdict; another hash stops the run with
  `rules changed after the first arm: frozen <a>, now <b>`.
  - Enforced by: `overgear.rules.freeze`, `overgear.rules.check`, `overgear.rules.differences`
- **One hold of the GPU per A-B-B-A.** One reservation and one take of the lock from A1 to A2, so nothing gets in between (a hold that passes
  `max_hold_minutes` says so in the log). A resumed `abba` runs the arms that are left in one hold, unless the ones that ran are older than
  `verdict.max_arm_gap_minutes` (20 minutes): then the batch puts them aside (`<series>/stale-<n>/`) and runs all four again. An arm whose engine
  never started, or that is still to be run again after a disturbance, has not run. The arms of a `sweep` are groups of one: a hold ends when the next
  arm would not fit in `max_hold_minutes` (120 minutes), estimated from the arms that ran, and other jobs may take the lock between two holds.
  - Enforced by: `overgear.series.run`, `overgear.batch.stale_arms`
- **A disturbed arm is run again once, before the next one.** One disturbed arm takes the word of a whole A-B-B-A, and a second run costs one arm.
  - An arm that ended disturbed, before its start or while it ran, is run again at once (`repeat_disturbed`, 1; 0 goes on without): in the same hold,
    after the same waits for a free card and a quiet machine. A lost reservation ends the hold, and the arm is the first of the next one.
  - The second run takes the arm's name and place. The first is kept whole in `arms/<arm>/disturbed/`, no verdict reads it, and `RESULT.md` names it
    with its reasons.
  - A second run that is disturbed too stays, with verdicts "not evaluated", and ends the second runs of the whole series until one arm has run
    quietly. So a program that holds the machine for hours costs a series one second run and not one for each arm.
  - An arm that failed, or whose engine never became ready, is not run again. An exploration follows the same rule.
  - One failure is not the arm's: ROCr 7.2.4 aborts an engine on HIP at random. An arm that ended so is run again once, as a disturbed one is; the
    second time it has failed. Where it comes from: an A-B-B-A of Nano lost its word to one abort at request 30 of 56 of its second arm (2026-12-30).
  - Where it comes from: nine of the 65 finished A-B-B-A on disk on 2026-12-22 have a disturbed arm, and 147.6 minutes of arms ran after it for no
    word; one arm more is 4.5 minutes, and seven of the nine have one disturbed arm only.
  - Enforced by: `overgear.series.run_again`, `overgear.series._ended`, `overgear.arms.keep_disturbed`, `overgear.arms.runtime_aborted`,
    `overgear.seriesresult.disturbed_arms`, `overgear.explore.run`
- **An arm that was off a card with room for it has no word, and ends its comparisons.** More than 64 MiB of what the engine asked of the card were
  made in the PC's memory while the card had at least as much free (`engine_memory` of `arm.json`): the arm was slowed by the moment in which a buffer
  was made, not by its start. It is not run again, because the same start does the same, and it is no base of anything. An arm on a card that was full
  is judged: that is its own speed. Memory that the driver took off for a moment (`evicted`) marks no arm. Where it comes from: on 2026-12-29 one
  start read a prompt 6.8 % faster in one series and 41.6 % slower in the next, with 1.0 GiB there and 2.0 GiB of the card free; with the buffer on
  the card, 6.7 % faster.
  - Enforced by: `overgear.seriesresult.off_card_arms`, `overgear.arms.made_elsewhere`, `overgear.arms.card_had_room`, `overgear.series.no_word_left`,
    `overgear.explore.load_base`
- **The model that drives a campaign does not run it.** Its reservation would stop the driver's own engine. A GPU command refuses before anything
  starts or changes. The driver is known by `ANTHROPIC_MODEL`, which `firemine claude` sets, compared by the model's file and not by a name. Another
  local model, a Claude model and no variable go through. A duel refuses a driver that is one of its files.
  - Enforced by: `overgear.handoff.refuse_own_driver`, `overgear.handoff.refuse_own_driver_files`, `overgear.series.gpu_hold`,
    `overgear.handoff.driver_model`
- **An arm that cannot be set up fails alone; the series goes on with the arms that can still be judged.**
  - Each arm is planned again on the machine as it is when it starts: the first ones on all the memory, those after one that passed on the card alone.
  - Something wrong with the machine (`overgear.gate.GateError`: a card that is not free, an engine that a system update broke) stops the series, and
    a resume runs that arm.
  - An arm that is refused for its own sake (the memory cannot hold it, a flag that its engine does not take) is a failed arm:
    `refused before the engine started: <the refusal>`. A resume does not run it again.
  - An arm that failed, stayed disturbed or was off the card makes every verdict of its comparisons "not evaluated", so the arms that only those
    comparisons need are not run: `refused before the engine started: not run: <which arm, and why>`. No arm is held back after an engine that never
    became ready (`max_start_failures`: the next arm tells a bad arm from a hung card), nor in a series that judges nothing. In a batch, arms are
    given up so only while the launcher still holds the reservation and the card is free: else the machine may be at fault, and the series stops with
    no result, for the batch to go on with later.
  - An arm that would break an invariant (another model file, quantization or context: `overgear.arms.InvariantError`) stops the series.
  - Enforced by: `overgear.series.run`, `overgear.series.no_word_left`, `overgear.arms.write_refused`, `overgear.arms.run_arm`
- **An interrupted series resumes; it never starts again.** `resume` checks the frozen rules, takes over the arms that have a result, and runs only
  the missing ones in the order of `SERIES.json`; the waits between arms are held to `verdict.max_arm_gap_minutes` as ever. A rule that is newer than
  the series is taken at its default, and `RESULT.md` says so (`overgear.rules.added_later`); rules that an older overgear froze for another meaning
  are refused.
  - Enforced by: `overgear.series.resume`
- **A series is not made twice, and a result is not written over.** `create` refuses a name that exists, `run` a series that has started, and `resume`
  one that has not. `resume` of a finished series gives back its result as it is: a later change of a rule does not move a word that `adopt` cited.
  - Enforced by: `overgear.series.create`, `overgear.series.run`

## The verdict

- **Three words, one rule.** `faster` needs all four: every new arm median above every old arm median, and the pooled difference of the arm medians
  larger than the old arm gap, larger than the new arm gap, and more than 3 % of the old value. `slower` is the mirror image. Anything else is
  `no difference measured`. Every comparison is strict.
  - Enforced by: `overgear.stats.verdict`
- **A change of how a prompt is read is no change of the decode.** Where the arms differ only in how large the steps are that read a prompt (`-ub`,
  `LLAMA_UBATCH_SHORT`), the word of a decode cell is that of the verify windows a second, by the same rule: another grouping of the prompt rounds to
  another text, and a text whose drafts are accepted less is no slower engine. `speed_word` keeps the word of the tokens a second.
  - Enforced by: `overgear.seriesresult.prompt_steps_alone`
- **A target is reached only if every new arm median is at or above it.**
  - Enforced by: `overgear.stats.reached`
- **A run that another job disturbed, or an arm that failed, gives no verdict.** The cell says `not evaluated (arm A1 failed, arm B2 disturbed: ...)`
  and the job exits with 3. A verdict is never made from one pair of arms.
  - Enforced by: `overgear.series.run`, `overgear.seriesresult.disturbed_arms`, `overgear.arms.burst`
- **A request that the machine spoiled is not in the verdict, and an arm or a comparison with too little left is "not evaluated", never "no difference
  measured".**
  - A request is paused when the engine printed a pause for it (`kfd_pauses`), or when the kernel kept the engine's queues evicted for 100 ms or more
    (`kfd_evicted_ms`; for a prompt reading, from 1 % of its own time and 100 ms at least). A Vulkan engine has neither.
  - All the arms are judged on the same requests: those that every one has a figure for and that none had paused.
  - The comparison is made only while `verdict.min_unpaused_share` (40 %, rounded up) of the timed requests are left:
    `not evaluated (0 of 10 u5 requests left to judge in all 4 arms, at least 4 needed; paused by the graphics driver: df21 10 of 10)`.
  - The counter does not say who caused a pause. When the new arms alone have paused requests, read the cell as unproven and not as a gain.
  - Two arms must have run on the same machine: the VRAM in use before their start within `verdict.max_vram_before_gap_mib` (256 MiB) and the same
    `machine_state` (the card's profile, cap and clock, its link, the CPU's governor and clock, the scheduler, the kernel), else
    `not evaluated (machine regime differs: ...)`. A new boot alone is no difference, and neither is a figure that an older arm did not record.
  - Enforced by: `overgear.seriesresult.paused`, `overgear.gate.machine_state`
- **A speed counts only when the answers are still the model's.** Each old and new arm are compared on the prompts that both answered, over `u2`,
  `u5`, `w1`, `w2`, `w4` and `w5`. An answer shorter than `answers.early_share` (0.9) of its cap ended early, and a sign test of the prompts that
  ended early in one arm only fires from `answers.max_p` (0.05): six one way and none the other, or eight and one. A share of accepted drafts that
  moves by more than `answers.accept_shift` (0.2) fires too. Then every cell says `not evaluated (<what was seen>)`, and an exploration `unclear`.
  Arms of different sampling, and a failed arm, are not compared.
  - Enforced by: `overgear.answers.check`, `overgear.seriesresult._cells`, `overgear.explore._judged`
- **A model that repeats itself without end has no speed.**
  - What is counted: the text of an answer, thinking included, is cut into pieces (a word of at most 16 characters, or a sign), and its share is that
    of its runs of 16 pieces in a row (`REPEAT_RUN`) that already stood earlier in it. An answer is long from 200 pieces or more (`REPEAT_PIECES`) or
    as many tokens. Two numbers are kept, never the text.
  - Of the different prompts that had a long answer, half of them and two at least with a share of 0.5 or more (`REPEAT_SHARE`) fail the arm:
    `the model repeats itself without end: ...`. One workload fails it by itself too, when it has 4 long answers or more (`REPEAT_LEAST`) and 0.75 of
    them or more (`REPEAT_OF_ONE`) have that share: a model may be sound on short prompts and turn in the long ones of `cc`.
  - Where the numbers come from (2026-12-22): The 741 different answers of nine good model files have a share of at most 0.36 when they are long and
    0.45 when they are short, this repository's Python 0.44; an answer made to say its first 20 pieces for ever has 0.91 or more at 256 tokens. A good
    model loops now and then: if each answer did in 5 of 18 cases, as one here did, half of ten would refuse a good model in 11 % of the arms, and
    three quarters in 0.1 %.
  - What the rule does not see: a circle that begins after the first half of an answer; the arguments of a tool call, which counts as a good answer
    from 200 tokens on; one letter without end at a cap of 256 tokens (`u5` shows it, `u2` alone does not); blank lines without end; and one workload
    of which fewer than three quarters of the long answers turn. So a clean arm is no proof that a long context is computed: a model that breaks from
    20,000 tokens on fails all of the 152 real arms with coding sessions, one that breaks from 24,000 on 27 of them, and from 30,000 on none.
  - Enforced by: `overgear.answers.endless`, `overgear.arms.run_arm`
- **A speed counts only when the changed engine computes what its base's does.** An exploration whose arm runs another binary than the base's
  (strata-nemochonk) starts each engine once before the timed arm, with the same forced answers, and judges the new engine's distributions against the
  base's, with the base's own repetition as the floor. `far` runs no timed arm; `unsure` runs it, and the numerics come before any adoption. A series
  starts no engine for this: an arm whose binary has a `far` record says `not evaluated`. It is the sameness of two engines and not their correctness:
  `ncnumerics` still comes before any adoption.
  - Enforced by: `overgear.same.verify`, `overgear.same.judge`, `overgear.explore.run`, `overgear.seriesresult._cells`
- **A winner of `improve` is the next base only when its numbers are proved (strata-nemochonk, llama.cpp).** For llama.cpp by the class of its cures:
  the exactness probe when they are `bitwise`, the numerics when they change the arithmetic, nothing when they only choose drafts. For
  strata-nemochonk `ncnumerics`, with the arm's own options. One that did not pass is `refused` with the record's `why` and not offered again on this
  binary, and a bundle gives way to the single best cure. When the check cannot be made, the winner stays the base and `IMPROVE.md` says that its
  numbers are not proved. The loop changes no limit and accepts no failed record, and its trials clear nothing for `adopt`.
  - Enforced by: `overgear.improve.Loop._settle`, `overgear.improve.Hands.prove`, `overgear.ncnumerics.prove`, `overgear.numerics.prove`
- **A change is kept only when it is `faster` on a primary workload and no other workload is `slower`.** `no difference measured` is not a gain.
  - Enforced by: the driver ([PROCEDURE.md](../PROCEDURE.md), phase 8)
- **Intervals never replace the verdict.** `overgear.stats.bootstrap_ci` gives a reproducible 2.5 % to 97.5 % interval, and the verdict never looks at
  it.
  - Enforced by: `overgear.stats.bootstrap_ci`

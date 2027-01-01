# overgear rules

The measurement discipline of this project. A rule here is a check in code: the program refuses the run, waits, stops the engine, or labels the
result. What cannot be a check is in the [last section](#what-the-code-cannot-enforce-the-driver-keeps-these), and the driver keeps it.

| Read | For |
|---|---|
| [rules/machine.md](rules/machine.md) | the lock, the card, the quiet machine, the memory guard, the power-offs; what an arm is; the workloads |
| [rules/series.md](rules/series.md) | the order of a series, disturbed arms, and how a verdict is made |
| [rules/answers.md](rules/answers.md) | when a change that alters the answers passes, and the quality of a file |
| [rules/code-jobs.md](rules/code-jobs.md) | what a driver may change, how a change is judged, how a pin moves |

A test fails when a function named in these files does not exist, and when a number differs from the code's default. `overgear.gate.card_free` is the
function `card_free` of `overgear/gate.py`.

**To change a number for one series**: `--rule key=value` (`series new`, `baseline`, `profile`, `screen`, `confirm`, `numerics`, `duel`, `quality` and
`improve`, there for every series of its loop), or its `RULES.json` before it starts. The change is part of the frozen hash, is checked when the file
is frozen (`overgear.rules.validate`: no unknown or missing key, the kind of value of the default), and is written in `DIARIO.md` and beside the hash
in the report (`RESULT.md`, `DUEL.md`, `QUALITY.md`). The keys: [RULES.json](reference/dossier.md#rulesjson-and-ruleslock). A default is the user's
to change ([MAINTAIN.md](MAINTAIN.md#change-a-limit)).

## The contract: X, Y and Z do not move

- **Every arm runs the campaign's model file, its quantization and its context.** Before an engine starts, the arm is compared with
  `stato.json["invariants"]`:
  - every `-m` and the registered file must be the campaign's file;
  - Y must be the quantization word of the file's name (`UD-IQ1_S`) or the name of its header's `general.file_type` (`Q8_0`): unsloth's dynamic files
    say one thing in the header and another in the name, and either is Y;
  - every `-c`, `--ctx-size`, `--max-context` and the option `max_context` must equal Z, and one of them must be set.

  A difference is refused and names the field (`model`, `context`, `quantization`, `files`). The planned launch of each arm is compared too, when its
  series is planned, so a break is refused before the launcher's engine is stopped. `intake` accepts the header's word for the quantization only when
  that kind holds at least half of the file's weights or more than any other kind (`UD-IQ1_S` files say `Q8_0` in the header and are 0.2 % Q8_0).
  - Enforced by: `overgear.arms.check_invariants` (`overgear.arms.quant_matches`), called by `overgear.arms.run_arm`; `overgear.phases.check_launch`,
    `overgear.phases.check_quantization`
- **The model's files are hashed once, at intake, and every arm checks that they have not changed.** `intake` records path, size, modification time
  and sha256 of every shard in `stato.json["invariants"]["files"]`. An arm compares size and time only: to hash tens of gigabytes before each would
  cost minutes. A file that differs or cannot be read, and a campaign with no recorded files, are refused (`files`).
  - Enforced by: `overgear.phases.hash_files`, `overgear.campaign.Campaign.record_files`, `overgear.arms.check_invariants`
- **A campaign needs Y and Z when it is made.** `new` refuses a missing `--quant` or `--context`, and a context that is not a positive integer.
  - Enforced by: `overgear.campaign.Campaign.create`
- **The phases run in order, and each closes with a written decision or reason.** A phase does not start while an earlier one is `pending` or
  `running`; `decide` and `skip` refuse an empty text.
  - Enforced by: `overgear.campaign.Campaign.start_phase`, `overgear.campaign.Campaign.decide`, `overgear.campaign.Campaign.skip`

## What the code cannot enforce (the driver keeps these)

- **Who decides.** The driver of a campaign, with the reason in `PIANO.md`; an `upgrade` decides by its written rules and asks the user what is theirs
  ([who decides what](PROCEDURE.md#who-decides-what)).
- **No CPU or disk work during a measurement**: no recursive search over `~/.cache/firemine`, `models/` or the repository, no builds, no tests, no
  other agent reading the tree. The quiet check and the guard's samples see the damage (the arm is `DISTURBED`) and cannot prevent it. Work that must
  go on belongs on a CPU set of its own, half of the processor at most.
- **Never `pkill -f` or `pgrep -f`**, and never kill a process that you did not start: a pattern in your own command line matches your own shell.
- **Never touch a disk that is not firemine's**, such as one with another system (its name can change at a boot, so look: `lsblk -o NAME,MODEL`); no
  `sudo`.
- **Do not restart the launcher or stop its engine by hand during a campaign**: overgear's reservation hands the card over and back. How it is
  restarted is in [agent-guide.md](../../docs/agent-guide.md), section 3.
- **Commits, pushes and deletions need the user's own yes**, except the local commits of `adopt`, `bump commit`, `bump undo`, `upgrade`, `brain set`,
  `clues close`, `cookbook learn`, `arch land`, the two of `clues land` and the one of `clues undo` (the user's yes to the work covers
  them). Each commits its own files alone, by `overgear <overgear@localhost>` (`git commit -- <paths>`), and refuses or saves apart what
  somebody else changed in them:
  - `adopt` (and `adopt --again`): `docs/amd-rdna3.md`, the repository files that the campaign made (`repo_files`) and its recipe
    (`overgear.adopt.adopt`);
  - `clues land`: a correction of firemine's own source that passed every check of its code job and that somebody other than its writer read, or with
    `--by-review` a fresh session of the brain that approved this very change (`overgear.cluefix.land`, `overgear.review`), and the lesson of its
    clue. The user did not ask for it, so they are told in one line what was corrected and the command that takes it back; `clues undo` never touches
    the fix of a person (`overgear.cluefix.undo`);
  - `upgrade`: the record and the recipes that it finds uncommitted, and before a bump what else was changed in the files that the bump takes whole
    (`overgear.remedies.keep_the_changes`).

  Nothing is pushed. overgear deletes only its own working directories, and a model file only by the user's press on its name
  (`overgear.leftovers.remove`).
- **Never trade speed or the context for quality or stability**, and keep the chat model in its abliterated version (this project's own choice; `--not-abliterated-ok` accepts any other): a change that lowers tok/s or Z
  is not a result of a campaign.
- **A change that alters the answers needs a numerical gate** before adoption (`overgear.kl.gate`, [phase 9](procedure/09-numerics.md)). By the class
  of the knob:
  - `bitwise`: the exactness probe must say `identical`. One that differs is a contradiction and stops the campaign (`upgrade` leaves the knob out and
    goes on). A Strata engine has no probe: `scripts/overgear numerics` must say exactly 0 (`ratio` 1.0, mean KL20 0). A pass inside the absolute
    limits says that a change is small, not that it is exact;
  - `changes`, and `rounding` whose `numerics` is `kl`: the gate;
  - `rounding` whose `numerics` says that the target verifies every draft (the drafter knobs, `overgear.knobs.DRAFTS_VERIFIED`): the speed verdict
    alone, with the class written in `PIANO.md`; a probe that differs is expected and decides nothing.

  A strata-inkling change has no gate (its engine has no `STRATA_FOLLOW`): say "unchecked numerically". `overgear exact` is no gate: identical answers
  on six prompts prove nothing for the rest.
- **Unseen prompts are the judge.** `u2` (prose) and `u5` (code) send ten different prompts, one request each; `w2` and `w5` repeat one prompt, and a
  repeated code prompt flatters the caches by about 25 %. The code gives every workload its verdict and does not tell them apart: decide on `u2` and
  `u5`, take `w2` and `w5` as reported beside them, and never call a change faster on `w5` alone. `confirm` refuses a set without `u2` and `u5`
  (`overgear.phases.confirm`; `--without-primary "<why>"` for the rare series that cannot have one). `adopt` refuses an arm whose series says `slower`
  on a workload or `faster` on neither (`overgear.stats.decision_problem`); a long prompt (`w4`, the brain's `cc`) has a second cell,
  `<workload>.read`, whose `faster` keeps a change and whose `slower` drops it.
- **No edit of the firemine repository or of an engine checkout while a batch runs.** The escape check compares what the repositories hold before and
  after a session and cannot tell a driver from the user, another agent or a build script: the attempt would be `escaped`
  ([the pitfall](pitfalls/code-jobs.md#the-escape-check-cannot-tell-a-driver-from-the-user-editing-the-firemine-repository-during-a-batch)).
- **What a session edits runs when it builds.** The rules confine the session's own tools, not the build that `code build` starts: the tree's build
  scripts and the lines that it added to the tests run as the user's own account. The user's credentials are hidden from the build, and nothing else
  is: it can write where the user can and reach the network. The escape check sees a change afterwards and does not stop it. The checks of an engine
  job and the arms that measure it run the built engine with no wall at all.
- **Never edit `PIN=` or a patch file of an engine by hand, and never run a build script without `--tree` while a batch, a series or a job of a
  campaign or a duel runs.** The numerics and a duel load the engine's libraries again at every step, for hours and with no lock held, and a build
  leads the launcher's engine and the checkout to the new commit under whatever runs. `bump adopt` and `bump undo` look for what runs; a build script
  does not. `overgear.bumpadopt.adopt` notices a script or a patch folder that is not what the bump replayed, and `overgear.trees.make_tree` refuses a
  checkout that is not at the pin, but nothing stops the edit itself ([Moving an engine's pin](procedure/bump.md)).
- **The driver table is the user's.** Nothing writes `config["overgear"]["drivers"]`, and with no word of theirs the brain works alone: the driver
  `claude` sends a job's code out of this machine.
- **Report the distribution and the worst runs**, small regressions included, and do not call a slowdown noise without evidence
  ([AGENTS.md](../../AGENTS.md)).

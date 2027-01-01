# Upgrade: its rules, how it goes on, its files

## The rules in place of a question

What a programmer would be asked is settled by a rule of `overgear.remedies`, with nobody asked. A rule changes one thing and is used once for one
thing; the report has it under `## Decisioni`, and the figures are in `DIARIO.md`. None shortens the context, and none takes a slower start because it
is the safer one. What is left after a rule is a wait, or the question `failed`.

By the word that a phase cannot settle (`overgear.remedies.REMEDIES`):

- `engine`: no engine that suits the model can be started here, for a reason that is not the memory. Those that are not built are built, and the
  intake is made again. Else it waits.
- `kl`: no duel scored the answers of the file (no original that this machine can read, or a file larger than the memory). Its refusals are counted,
  and the phase is skipped: `nessun confronto con l'originale: <why>; <n> rifiuti su <m>`.
- `refusals`: the file refuses more than the limit. The next of `files`; then the question `abliterated`.
- `steps`: an engine did not say in how large steps it can read a prompt. It is not asked again in this campaign, so that all that is measured of it
  is of one start.
- `baseline`: an arm did not come to its end. It is made once more; then the engines that have a clean arm go on without it; with none, the next file.
  Then the question `failed`.
- `contradiction`: a probe of the screen contradicts the class that the catalog gives a knob. The knob is left out.
- `numerics`: the gate did not judge the arm, or does not pass it. The arm that it was made over is adopted, on strata-nemochonk once it has passed
  the engine's own check. With none before it, the question `failed`.
- `busy`: the chat had an engine running at each of the three tries to adopt. The step looks again after ten minutes, three times; then it waits.

And before the phases:

- **An engine that is not there** is built by the script of its family (`overgear.trees.FAMILIES`, never one that a message names), once. A script
  that would take away the engine in use before the new one is whole is not run.
- **Changes that nobody committed** (`record`): `adopt` and `bump adopt` commit whole files. What overgear wrote is committed by the step `limits`.
  What somebody else left in the files that a bump takes whole (`overgear.bumpdocs.MENTION_SPEC`) goes in a commit of its own,
  `chore(overgear): keep the changes found before upgrade u<N>`. Where git takes no such commit, nothing is touched and it is the question `failed`.

## The memory and the search of an upgrade

Two steps measure what no rule knows (`overgear.upgrademeasure`).

**`memory`**, between `drafter` and `files`: [`memfit`](machine.md#overgear-memfit), when `overgear.memfit.needed` says that the architecture was
never measured on the first llama.cpp engine that reads it. It is made with the file that they named, else the original, else the smallest of 4 bits
or more.

- With figures, `files` counts with them. A context that they named and that does not fit is the question `context`.
- When the engine does not load the file (`loads` false), another family's engine is tried, then a file of another repository; then it waits for an
  engine.
- When nothing was measured for another reason, the launcher's formula stands, and a rule says so.

**`improve`**, once the baseline is decided and before anything is profiled: [`improve`](improve.md#overgear-improve) on the arm of the baseline, for
at most 240 minutes in all.

- When it is finished, stopped by a person, out of time or failed twice, the install goes on with the arm that the loop stands at. After the adoption
  `next` goes on with a search whose time ran out.
- When it stopped for a power-off, it is the question `power`.
- `profile` is then skipped with the costs of the first round, and `screen` leaves out the knobs that the loop tried. `improve/INSTALL.json` keeps the
  loop as it was before the adoption moved its start.

## An upgrade that is there

**`--show [<uN>]`** (the newest by default) prints how it is and changes nothing: the state, the context, the files, the steps, what works now, the
question, and what goes on with it. For one that is `running` with nobody there it says
`Si è interrotto: per riprendere scripts/overgear upgrade --resume <uN>`.

**`--pause <uN>`** stops what the upgrade does, within `overgear.upgrade.POLL_S` (5 s) and the time that this takes, and says who has the card then:

- a job gets a SIGTERM and unwinds: its engine is stopped and the card is let go; after `overgear.upgrade.STOP_S` (180 s) it is killed;
- a batch of code jobs is paused as `batch pause` does;
- an installation (`adopt`, `bump adopt` to `bump commit`, `bump undo`) is waited for: half of one costs more than some minutes.

It stops nothing else. `La scheda video è libera.` is said only when nothing of overgear and no reservation is there; a model that the launcher keeps
loaded is named and not stopped.

**`--resume <uN>`** goes on with one that was paused, that waits, or whose runner was killed. The pause of its batch is taken back with it: do not use
`batch resume`.

**`--continue`** (`overgear.again`) goes on with what a restart cut, and tries again what is waited for. A timer runs it three minutes after each
start of the PC and at two every night (`scripts/overgear-continue.timer`; [docs/agent-guide.md](../../../docs/agent-guide.md), section 3, installs
it). It starts one job at most, and none while an upgrade is at work. Of the newest upgrade that is `running` with nobody there it judges, by the
first line that is true:

1. a clock limit is missing: it waits, `limits`;
2. the PC went off for the second time within 24 hours (`overgear.powerlog.repeated`): it asks `power`;
3. the PC went off: it goes on when the clock limits are in force, and asks `power` when nobody can say so;
4. its last two runners ended by themselves with no step finished: it asks `failed`;
5. anything else: it goes on, and they are told: `«<X>» riprende da dove era: <step>.`

With none, it tries the upgrade that waits and was tried longest ago. What they stopped stays stopped, and it touches no question, no loop and no
batch. Exit code 0, also with nothing to do.

**The report**, `AGGIORNAMENTO.md`, is written whole each time that the record is (`overgear.upgradereport`), in Italian. A heading with nothing under
it is left out:

- `## Installato`: the file, the context, the engine and its options, the drafter, the commit. `## Velocità`: what the search gave, and the speeds of
  text, code and reading. `## Prova`: whether the model used a tool.
- `## Decisioni`: what each rule and each phase decided. `## Domanda`: the open question and the command that answers. `## Non riuscito`: the step
  that failed.
- `## Sul disco`: what it downloaded and is not installed. `## Da provare`: what was not looked for, and the open bugs of the engines for a new
  architecture. `## Cervello`: which model is the brain, and why it is not the new one.

## Files of an upgrade

In `<lab root>/upgrades/u<N>/` (`overgear.upgrade.upgrades_root`). Its finds (`u<N>-<model>`, `u<N>-<model>-original`), its duel (`u<N>-<model>`) and
its campaign are where every other is. `<lab root>/upgrades/RUN.lock` is the turn of the upgrades: one at a time.

- `UPGRADE.json`: the record (below): all that a page needs. `RUN.lock`: held by the one that writes it, the runner or an answer.
- `DIARIO.md`: the journal for whoever repairs something: each command line, the reason of each choice, each error with its traceback.
- `AGGIORNAMENTO.md`: the user's report. `PAUSE`: there while a pause is asked for. `jobs/`: the job and its log.

### UPGRADE.json

What the user reads (`says`, `waits_for`, `answers`) is Italian. The keys that a page reads:

- `id`: `u<N>`. `state`: `running`, `asks` (it waits for their answer), `paused` (they stopped it), `waits` (it tries again), `stopped` (they left
  it), `failed` or `done` (the model is installed). In `stopped` and `failed` the model of before stays.
- `waits_for`: the sentence of a wait, else `null`. `wait`: `null`, or `what` (the word of `overgear.upgrade.PACE`), `step` (which waits) and `tried`
  (when it was last tried); a `card` has also `boot_id`.
- `asked`: what they asked, which their answers change: `words`, `quant`, `context`, `brain`, `path` (the file that they named), `campaign`, `repo`
  (the abliterated repository that they named), `abliterated` (`false`: one that is not is good for them), `refuses` (the one file that is good for
  them although it refuses too much), `large` (the one that is good although it is slow), `wait` (the question that they answered with a wait),
  `maker_code` (whether the program of the model's maker may run), `official` (the job whose written engine an official one is to replace),
  `after_power_off` (the next step may start although the machine went off with it).
- `steps`: those begun: `name`, `state` (`running` or `done`), `says`, `at`.
- `ask`: `null`, or the open question: `id` (`u<N>-q<n>`), `what` (one of `overgear.upgrade.QUESTIONS`), `says`, `answers` (by their number from 1)
  and `names`, what the answers cover:
  - `asked`: the changes that each answer makes. `by_card`: their words, when the models of a `name` came from the cards.
  - of a `disk`, a `drafter` and a `discard`: `files`, `builds`, `bytes` (that the disk gets back), `stats` (`{path: [bytes, mtime_ns]}`); a `disk`
    has `needed`, a `drafter` `among`.
  - `file` of an `abliterated`: the entry of `files`, with `refusals`, `prompts` and `slug`. `step` and `why` of a `failed`. `installed` of a
    `paused`.
- `answered`: their answers: `id`, `what`, `answer`, `text`, `at`, and `says` when nothing had to be deleted.
- `notices`: the last 20 that their desktop showed: `at`, `says`.
- `installed`: the model that was adopted, or `null`: `model_id`, `name`, `file`, `quant`, `context`, `engine`, `tok_s` (on `u2`), `brain`, `pictures`
  (the published model reads pictures, which it does not here).

The keys that the runner goes on from:

- `questions` (how many were asked). `child`: the command that runs now: `argv`, `pgid`, `start_ticks`, `job`.
- `model`, `original` (the names), `find` (`model`, `original`: the two finds), `reference` (`path`, `original`; `repo` and `quant` when only a header
  was read), `arch` (the job that writes the engine), `official` (`pin`, `passed`, `message`: what the judge said of an official engine).
- `bump`: `id`, `measured`, `unmeasured`, `refused` (why it is not adopted), `left`, `commit`, `newer`, `breaks`, `worked`, `undo` (`why`, `says`).
  `aged`: the release that failed and is not tried again: `pin`, `date`, `what`, `says`, `repeats`.
- `drafter` (`path`). `memory`: `about`, `engine`, `path`, `figures`, `why`, `failed` (starts of a file that a build did not load: `build`),
  `entries`.
- `context`. `files`: in the order to install them: `label`, `path`, `quant`, `size`, and for one that was left `refusals`, `prompts`, `slug`,
  `unmeasured` or `repeats`. `duel`, `slug`, `campaigns`.
- `rules`: what a rule decided: `at`, `what`, `says`, `gap`, `names`. `remedies`: `what`, `slug`, `about`.
- `brought`: what it downloaded: `repo`, `quant`, `files` (`path`, `bytes`, `mtime_ns`), `bytes`. A file with another size or time by now is theirs,
  and is not offered. `uses`: what it has chosen: no question offers one of them until it has ended. `refused`: the files that could not be downloaded
  since the last find.
- `works`: the try of the adopted model: `id`, `model`, `passed` (`null`: nothing was judged), `why`. `brain`: the check as the brain: `id`, `model`,
  `old`, `state`, `switched_at`, `why`.

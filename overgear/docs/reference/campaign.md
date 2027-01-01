# Commands of a campaign

## overgear new

```
scripts/overgear new <model-path> --quant <Y> --context <Z> [--slug <S>] [--despite <id> "<the user's words>"]
```

Makes the dossier of a campaign: `stato.json`, `PIANO.md`, `DIARIO.md`. The model file is read by `intake`.

- `model-path`: the file, or the first shard of a split one.
- `--quant Y`: what the file must be: the name of its header (`Q8_0`) or the word of its file name (`UD-IQ1_S`). They differ for unsloth's dynamic
  files; the header's word is accepted only when that kind holds at least half of the weights or more than any other. Every arm is checked against it.
- `--context Z`: in tokens. Every arm is checked against it.
- `--slug S`: lowercase letters and digits separated by single `-`; default from the file's name.
- `--despite <id> "<the user's words>"`: they want the campaign although the clue `<id>` is open. Write their own sentence, never one of yours.

Refused while a clue that this campaign would meet is open ([overgear clues](clues.md#overgear-clues)): `no-drafts:<engine>` for any model,
`memory-prediction` and `header-keys` for the same architecture. The ways out: `scripts/overgear clues close <id> --commit <sha>` with the commit that
fixed it, or, on **the user's word only**, `scripts/overgear clues close <id> --not-a-defect "<their words>"` and `--despite`. Refused too: a slug
that exists (`campaign '<slug>' exists`).

## overgear status

```
scripts/overgear status [<slug>]
```

The model, the quantization, the context, a line for each phase with its decision, and `next: <command>`. Without a slug, a line for each campaign. It
changes nothing.

## overgear next

```
scripts/overgear next <slug>
```

Prints one line: the command that comes next. On stderr, before it, the open clues that the campaign saw: they stop no campaign that is under way. A
line with `<...>` in it is a template: the phase's page says what to write for it.

- The user stopped the campaign: `stopped by the user (overgear pause, <when>): start nothing and end here; it goes on when they press Continua`.
  That is no command.
- A job runs: `scripts/overgear wait <slug> <job>`.
- The first open phase has not begun: its command. `numerics` is `ncnumerics` when the arm to adopt runs strata-nemochonk.
- A phase was [reopened](#overgear-reopen): its command again.
- A series was made and never started: `scripts/overgear run <slug> -- series run <slug> <sid>`. It started and has no result:
  `... -- series resume <slug> <sid>`.
- The report is missing: `profile-report`, `screen-report`, or `scripts/overgear run <slug> -- numerics-run <slug>`.
- `SCREEN.json` names `next_arms`: `scripts/overgear screen <slug> --base <arm.json> --again <word> --knobs <knobs>`: the fastest value was the last
  one tried. You may decide without it, and say why.
- An adoption failed or was cut: `scripts/overgear adopt <slug> --arm <arm.json>`. Another process makes it:
  `the adoption is being made by another process (pid <n>): wait for it to end`.
- All of the phase is there: `scripts/overgear decide <slug> <phase> "<what you decided>"`.
- Every phase is closed: `scripts/overgear brain check <model id>` when nobody tried the model as the brain; then `scripts/overgear improve <slug>`
  until its loop has finished; then what its winner still needs, and
  `scripts/firemine stop && scripts/overgear adopt <slug> --again --arm <campaign>/improve/ARM.json`.
- Else, also when what is left is a person's: `campaign complete: every phase is done or skipped`.

## overgear decide

```
scripts/overgear decide <slug> <phase> <decision...>
```

Closes a running phase with the written decision. Refused (`<phase> cannot be closed now: ...`) while a job runs, a series has no result and was not
dropped, the report is missing, or an adoption has not come to its end; `--force "<why>"` closes it all the same, and the journal keeps what it
overrode. The executor's process is refused (`decide is a call of Claude's`).

## overgear skip

```
scripts/overgear skip <slug> <phase> <reason...>
```

Closes a phase that is not run, with a reason. The earlier phases must be closed. Refused as `decide` is; and `intake cannot be skipped` while the
model's files are not recorded, because every arm needs them. Used by a speed check of a published quant ([Novelty checks](../procedure/novelty.md)).

## overgear reopen

```
scripts/overgear reopen <slug> <phase> <why...>
```

Sets a phase that is `done` back to `running`, so that its command makes its report again: for a report that overgear no longer reads, and for a phase
that needs one more series. Until the new report is there, `next` prints the phase's command and `decide` refuses.

- Which phases (`overgear.campaign.REOPENABLE`): `intake` (the same file only), `quality`, `screen` (with `screen --again`, until `confirm` is done),
  and `numerics` of an engine with a check of its own (`ncnumerics --again`). Any other:
  `<phase> cannot be reopened: a later phase was measured on what it decided`.
- Refused too once `adopt` is done, while a job runs, with no reason, and in the executor's process.

## overgear drop-series

```
scripts/overgear drop-series <slug> <sid> <reason...> [--force "<why>"]
```

Gives up a series that nobody will finish: `next`, `decide` and a batch no longer wait for it, and `series run` and `series resume` refuse it. It
stays on the disk, with `DROPPED.json` (`sid`, `reason`, `dropped`: the time, `forced`). Refused for a series that has its result, and while a job
runs unless `--force`; refused in the executor's process.

## overgear note

```
scripts/overgear note <slug> <text...>
```

Writes in `DIARIO.md` what the driver did and found: numbers, job ids, files.

## overgear brief

```
scripts/overgear brief <slug> [--task TEXT]
```

Prints the executor's brief (mode 2): the campaign, the phase, the next command, Claude's task and the documents to read. A campaign that the user
stopped has none (exit code 1).

## overgear exec

```
scripts/overgear exec <slug> [--model ID] [--task TEXT] [--max-turns N]
```

Runs the brief headless on a local model, through `scripts/firemine claude`. The executor may run `scripts/overgear` and read files, nothing else. It
blocks until the session ends, so start it in the background; the output is in `<campaign>/exec/<time>.log`. `--max-turns`: default 40. Its exit code
is Claude Code's; a session that makes the same call again and again is stopped (exit code 1).

It takes no GPU: the executor's own GPU work goes through `run` and `wait`. Refused, with nothing started:

- `no model is ready at the launcher: pass --model <id> (the local model that drives the step)`.
- `--model, <id>, is the model of this campaign` or `the model ready at the launcher, <id>, is the model of this campaign`: the reservation would stop
  it.
- `stopped by the user (overgear pause, <when>)`.
- ``<log path> exists: two `exec` started in the same second``.

## overgear run

```
scripts/overgear run <slug> -- <command...>
```

Starts an overgear command as a detached job, which survives the call: `next: scripts/overgear wait <slug> <job>`. For `series run`, `series resume`
and `numerics-run`. The commands of the phases start their own job: do not wrap them.

## overgear wait

```
scripts/overgear wait <slug> <job> [--max-minutes N]
```

Prints the job's log as it arrives. Its exit code is the job's own: 0; 3 (`series run`); 5 (`numerics-run`: an arm did not pass); 1; 143 (SIGTERM: a
kill, or the user's `Ferma`: `next` says which); 130 (Ctrl-C). 124 after `--max-minutes` (30) while the job still runs: call it again. 1 when the
job's process is gone without having written its end.

## overgear selftest-sleep

```
scripts/overgear selftest-sleep <seconds> [--exit-code N]
```

For the tests of the jobs only.

## The hidden option --root

`--root <dir>`, which some commands accept and the usage does not list, is the fake sysfs and procfs of the tests. Never give it in a campaign.

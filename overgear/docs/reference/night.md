# Night, pause, resume and hours

## overgear night

```
scripts/overgear night [--minutes N | --list | --leave <what> "<why>" | --take <what> | --due | --undo <nN> <step> | --wait <nN> <job>]
```

Has overgear work alone: it does what waits, one thing after the other, with no question, and writes a page for the user's morning. Without an option
it makes a night of `--minutes` (default 240, 30 at least) and starts its job. With nothing to do it says `Niente da provare adesso.`

**What waits**, read from the files each time (`overgear.nightwork.waiting`), in this order:

- `adopt`: a campaign whose loop kept a faster start that is not adopted: what its numbers still need, then `adopt <slug> --again`.
- `check`: an adopted model that nobody has tried as the brain: `brain check <model>`.
- `carry`: a code job that made an engine faster and passed everything, on the engine's pin of today: `bump new <family> --carry <cN>`, `bump run`,
  `bump adopt`, `bump commit`, from the step that is missing. A person's job is a person's to carry, and one that was taken out of the engine is not
  carried again.
- `batch`: an unfinished batch that a night, a loop or a clue made.
- `loop`: a campaign whose next step is `improve <slug>`: the model of the chat first, then the brain, then the newest adoption.
- `jobs`: code jobs that still have a build or a series to make: one batch of them all.
- `again`: a failed job of a loop, for a model that has not worked on it.
- `repair`: the first open [clue](clues.md#overgear-clues) that has a next step (below).
- `official`: a model on an [engine that overgear wrote](../procedure/written-engines.md#when-an-official-engine-comes), when the newest llama.cpp
  knows its maker's class: an upgrade of the same model is started. The releases are fetched at most once in 20 hours.

| The clue | The step of the night |
|---|---|
| a code job can correct it, and it has none | `clues fix <id>`, then its batch |
| its job passed on another commit than `HEAD` | `clues fix <id> --carry <cN>`, then its batch |
| its job passed on `HEAD` and nobody read it | `review <cN>` |
| the reader found what blocks it | `clues fix <id> --again "<what blocks it>"`, then its batch; twice for one clue, then a person |
| the reader approved that change | `clues land <cN> --by-review`, and the night ends: its process holds the modules of before |
| its job failed | a second job for a model that has not worked on it |
| its carried job failed | `clues fix <id>`, a new job on today's commit; after the second time, a person |
| refused by the reader with no finding, `refused`, `escaped`, not for a code job, or taken back | none: the page names it for a person |

**Its rules:**

- Left out: a campaign whose model has no file, or is larger than the card and the RAM together (one series would take longer than a night).
- No step begins with less than 30 minutes left, but `check`, `review` and `clues land`. With `config["overgear"]["window"]` the steps that run a
  batch begin only inside it.
- Each thing is done once a night. One that failed in two nights is left out for 14 days, and the page says so.
- Before each step it asks again: an upgrade that runs, a launcher or a card that does not answer, or a clock limit that is missing ends the night
  `stopped`.
- At the end, when nothing waits, it writes the recipes (`cookbook learn --all`). One notice tells the end. It never restarts the launcher.

**When none starts** (exit code 1; the sentence is the page's):

| Refusal | On the page |
|---|---|
| an upgrade is `running` | `Sto già installando un modello: prima finisco quello.` |
| `PAUSED.json` is there, and nobody pressed `Continua` since | `overgear è fermo: premi prima Continua.` |
| another job runs | `overgear sta già lavorando: premi Ferma, oppure aspetta che finisca.` |
| a clock limit is not in force | that of the limit |
| the PC went off twice in 24 hours, or the limits cannot be read | why; `scripts/overgear --after-power-off night` lets one start go |

**`--due`** is run by the daily service (`scripts/overgear-continue.service`). It makes a night when none began in the last 20 hours, nothing above
refuses, and the hour is in the window or, with none set, between 01:00 and 05:00. A night that was cut goes on with the minutes that it had left.
After two power-offs in 24 hours none starts, and `HELD.json` says why.

**`--list`** prints what waits, in its order, and what is left alone with its reason. It starts, writes and fetches nothing; `night` without an option
starts a night.

**`--leave <what> "<why>"`** takes a batch (`b14`), a code job (`c50`), a clue or a campaign out of the nights and of their page; a campaign takes
with it its loop, its adoption, its code jobs and the batches whose series are all its own. It is for what the user closed and for a job that was made
from a wrong figure. **`--take <what>`** gives it back. Both are kept in `<lab root>/nights/LEFT.json` (`{<what>: {"why", "at"}}`) and print the list.

**`--undo <nN> <step>`** takes back what a step put into the repository: a repair ([`clues undo`](clues.md#overgear-clues)) or a carry
([`bump undo`](bump.md#overgear-bump)). It ends with `Ho tolto la riparazione: vale dal prossimo riavvio del PC.` or
`Sono tornato al motore di prima: vale dal prossimo avvio del modello.`, and is refused with `Non c'è niente da togliere.`, while a job runs, and for
a carry that another one lies on. The change then waits for a person.

**How it is stopped:** [`pause`](#overgear-pause) leaves it `paused`, and `resume` goes on; an upgrade that begins ends it. An adoption or a landing
is finished first. `night` is refused to the headless executor of `exec` (`OVERGEAR_EXECUTOR`).

## overgear night-run

```
scripts/overgear night-run <nN>
```

The job of [`night`](#overgear-night): works until nothing that waits fits into the minutes left. A night that was cut or paused goes on. Exit code 0
when it ended by itself, `stopped` too; 143 when it was told to stop.

## Files of a night

In `<lab root>/nights/n<N>/`: `NIGHT.json` (the record), `NIGHT.md` (the page of the morning, in Italian, with no command and no id), `DIARIO.md`
(each command, its output and each error, for whoever looks for a cause), `STOP.json` (`{"why", "at"}`: who told it to stop; there until the night has
read it), `RUN.lock` and `jobs/`. `<lab root>/nights/HELD.json` (`{"at", "says"}`) is there while power-offs keep the nights from starting.

NIGHT.json:

- `id`, `minutes`, `spent_s` (the seconds that it has worked), `started`, `ended`.
- `state`: `running`, `paused`, `stopped`, `done`. `why`: of one that was stopped. `says`: the sentence of its notice.
- `child`: what works for it now: `{"argv", "pgid", "start_ticks", "job"}` or null. `people`: the last part of the page.
- `steps`: for each:
  - `kind`, `what`, `key` (what tells one thing from another, in the next nights too).
  - `state`: `running`, `done`, `failed`, `stopped`. `result`, `reason`: how the page says that it ended (`non passa i controlli`, `non è più veloce`,
    `non si riesce a costruire`, `si è interrotto per un errore`).
  - `argv`, `job`, `batch`, `bump`, `began`, `ended`; `says`; `faster` (`[{"model", "workload", "tok_s", "before"}]`).
  - `undo`: `["clues", <id>]`, `["bump", <pN>]` or null. `undone`: when it was taken back.

## overgear pause

```
scripts/overgear pause
```

Stops whatever of overgear runs and gives the GPU back. The user's page runs it for `Ferma` and shows its last line. Each work is stopped in the way
of its kind:

- an **upgrade** first, and it is asked ([`upgrade --pause`](upgrade-rules.md#an-upgrade-that-is-there)): it stops what works for it. One that only
  waits goes in the record too, so that nothing takes the GPU at two in the night;
- the [**night**](#overgear-night), which ends its own child;
- a **batch** is asked, not signalled: a cut attempt would count against its driver;
- what **adopts** (`adopt`, `bump adopt`, `bump commit`, `bump undo`) is finished and never cut:
  `overgear finisce l'installazione in corso, poi si ferma.`;
- every other **job**, a [repair](mend.md#overgear-mend) too, gets SIGTERM and ends with 143. One that still runs after 90 s has its scope stopped.

What is about to stop is written first in `<lab root>/PAUSED.json` ([Files of a campaign](dossier.md#files-of-a-campaign)). While it names a job of a
campaign, [`next`](campaign.md#overgear-next) of that campaign is no command.

| Last line | Exit code | When |
|---|---|---|
| `overgear è fermo: la scheda video è libera.` | 0 | everything has ended |
| `Nessun lavoro di overgear è in corso.` | 0 | nothing ran |
| `overgear: la scheda video è ancora usata da un comando avviato a mano (<reason>): fermalo nella finestra da cui è partito` | 1 | a command that is no job holds the card |
| `overgear: <dossiers> non si è fermato in due minuti: premi di nuovo Ferma` | 1 | a job or a batch did not end |
| `overgear: «<words>» non si è fermato: premi di nuovo Ferma` | 1 | an upgrade did not end |
| `overgear: overgear si sta già fermando o riprendendo` | 1 | another `pause`, `resume` or answer is at work (`<lab root>/PAUSE.lock`) |

`pause` and `resume` are refused to the headless executor of `exec` (`OVERGEAR_EXECUTOR`).

## overgear resume

```
scripts/overgear resume
```

Takes up again what `pause` stopped; the user's page runs it for `Continua`. First the batches, then the works, then the upgrades:

- a batch that was a job of its own is resumed; of any other only the pause is lifted, and its bump runs it again;
- a work is started again with the same words, and goes on from its files (`series run` becomes `series resume`);
- an upgrade goes on ([`upgrade --resume`](upgrade-rules.md#an-upgrade-that-is-there)), the one that worked first;
- then what [`upgrade --continue`](upgrade-rules.md#an-upgrade-that-is-there) does, also with no `PAUSED.json`.

What was started is taken out of the file. What could not start stays in it for the next `resume`, with its reason: the lab runs one batch or bump at
a time (`è in corso un altro lavoro sui motori (<id>)`).

- `overgear riprende: <n> lavori.` (`1 lavoro`): exit code 0.
- `«<X>» riprende da dove era: <step>.`, `Provo di nuovo con «<X>».`: 0, an upgrade alone went on.
- `Non c'è niente da riprendere.`: 0.
- `overgear: <dossier> non è ripartito: <why>`: 1; one sentence for each.
- `overgear: overgear si sta già fermando o riprendendo`: 1.

## overgear hours

```
scripts/overgear hours <slug> [--against <slug>]
```

The hours of the GPU that a campaign took, by phase and by arm: it writes `ORE.md` and prints it. An upgrade that ends does it by itself. No GPU.

- **What is counted:** every hold of the GPU lock, from the moment it is held to its release: not the wait, and not the builds and CPU checks of a
  batch. A batch counts each series and numerics for its campaign. A duel, an exam and a bump are of no campaign. The holds are in `hours` of
  [stato.json](dossier.md#statojson).
- **What the ledger lacks** (holds of before it, and those that a kill or a power-off cut: `2 (1 cut)`) comes from the load logs, which are kept for
  30 boots: run the command before they go. A hold that runs now is not in the table: ``now: `series s1 of <slug>` holds the GPU since <time>, <n>
  minutes: not in the table``.
- **The phases** are the campaign's, then `improve` (parts: `profile`, `pair`, `explorations`, `series`, `proof`, `search`, `build`, `planning`,
  `other`) and `by hand` (`explore`, `same`, `kernel`, `probe`, `experts`).
- **The table** has for each part `holds`, `minutes`, `share`, and of its arms: `arms` (how many started an engine), `minutes per arm` (of a whole
  one, with its load), and `spared`: what a rule of overgear left out: `not run`, `cut short`, `left out by the recipe`, `left to the loop`. A row
  that is of no arm has `-`.
- The first line is the user's: `In tutto 5,1 ore di GPU; la voce più lunga è quality, 33 %.` The duels that the campaign cites are on a line of
  their own, out of the total.
- `--against <slug>` puts another campaign beside it, and shares each difference out in `how many` (more or fewer arms), `how long` (the minutes of an
  arm, which is the model's speed) and `the rest`. The other campaign is only read.

Exit code 0, 1 for a refusal, 2 for a mistake in the command line.

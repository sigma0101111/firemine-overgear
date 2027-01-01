# Upgrade: a model from its name to the chat

## overgear upgrade

```
scripts/overgear upgrade "<X>" [--quant Y] [--context Z] [--brain]
scripts/overgear upgrade --campaign <slug> [--brain]
scripts/overgear upgrade --answer <uN> <question id> <n>
scripts/overgear upgrade --show [<uN>]
scripts/overgear upgrade --pause <uN>
scripts/overgear upgrade --resume <uN>
scripts/overgear upgrade --continue
```

Takes a model from the words that the user types to its adoption, with nobody to drive it (`overgear.upgrade`). It makes the dossier
`<lab root>/upgrades/u<N>/`, says **before any download** what it will download at most and what stays free on the disk, and leaves the rest to the
job [`upgrade-run`](#overgear-upgrade-run). Every choice is a written rule of `overgear.choose`; the user is asked only what is theirs, in Italian and
with the answers ready. **Whatever happens, the models that were installed still are**: nothing touches them, nothing is pushed, and nothing is
deleted but what an answer that they pressed names.

- `<X>`: the model as they say it (`"muse glimmer 1.5"`), the id of a repository, the address of its page on huggingface.co, the name of a published
  file, or the path of a file on the disk. The quotes may be left out; after `--` a name may begin with `-`. The id of an abliterated repository is
  their choice of that version.
- `--quant Y`, `--context Z`: their own, and nothing changes them but an answer of theirs. Without Y the files to compare are chosen; without Z the
  context is the longest of the trained one (at most 1,048,576) and 524,288 at which a file of 4 bits or more fits.
- `--brain`: once installed, the model is checked as the brain of overgear and, when it passes, made it ([overgear brain](exams.md#overgear-brain)).
- `--campaign <slug>`: takes up a campaign where it is; what its driver decided and measured stands.
- `--show`, `--pause`, `--resume`, `--continue`: an upgrade that is there ([its rules](upgrade-rules.md#an-upgrade-that-is-there)).

It prints what it does, `file: <UPGRADE.json>`, `file: <AGGIORNAMENTO.md>` and one last line: `next: scripts/overgear upgrade-wait u<N> <job>`, or for
a question its numbered answers and `Per rispondere:` with the command. Exit code 0; 6 (`overgear.batch.PAUSED_CODE`) when it was paused meanwhile;
130 after a Ctrl-C while it searches, which pauses it too; 1 with one line on stderr for a refusal, which changes nothing:

- `Manca il nome del modello.`, `Scrivi un modello oppure --campaign, non tutti e due.`, `Non c'è nessun file <path>: ...`: the arguments
- `Prendo i modelli solo da huggingface.co: ...`, `Questo indirizzo non è la pagina di un modello: ...`: an address of something else
- `<path> non è un modello che si possa usare, o ne manca un pezzo.`, `<path> non dice com'è compresso: ...`, `<path> è in <its own>, non in <Y>.`:
  the file
- `«<Y>» non è un tipo di compressione: per esempio Q4_K_M.`: `--quant`
- `upgrade is a call of Claude's ...`: the executor may neither start an upgrade nor stop one
- `<uN> aspetta una tua risposta: ...`, `<uN> è già in pausa.`, `<uN> è già finito.`, `<uN> sta già andando avanti.`: `--pause` or `--resume` of an
  upgrade that is not in that state

### The steps

Each is skipped by a later run when the record says that it is done, but for `limits`, and each goes on from the files that a killed run left. Each
command is a process of its own; what it prints is in `DIARIO.md`.

- `limits`: the clock limits against the power-offs are in force, the launcher answers, and `docs/amd-rdna3.md` and `overgear/recipes/` are committed,
  because an adoption would refuse beside changes. Every run makes it again.
- `find`: the model that they named, its repositories and those of its original ([overgear find](find.md#overgear-find)). It says whose the model is
  when the name is not what they typed.
- `reference`: the file of the original that the others are scored against. For an architecture that no engine reads and no release has, an engine is
  written here first ([overgear arch](written-engines.md#overgear-arch)). An original that is larger than the memory is not fetched: a duel would read
  it from the disk for every token.
- `bump`: an engine that suits the model and is not there is built. For an architecture that no build reads, `llama-next` moves to the oldest release
  that reads it: the brain and the model of the chat are measured in full on it and must lose nothing, or it is not adopted (`bump undo` gives back an
  engine that was). A release that failed is not tried again: the upgrade waits for one that is 7 days younger
  (`overgear.upgradeengines.RETRY_RELEASE_DAYS`).
- `drafter`: the drafter file (DFlash2 or DSpark) of a model with no head that drafts. It comes before the files because it takes room on the card.
- `memory`: what the model holds of the card, by real starts, when its architecture was never measured on that engine
  ([the memory](upgrade-rules.md#the-memory-and-the-search-of-an-upgrade)).
- `files`: the context and at most three files, asked of the launcher's own count. One that does not fit gives way to the next.
- `tool`: the program that scores them, when it is missing or old.
- `duel`: the order in which to install them. A file that is no copy of the original (another tokenizer, another number of layers) is not scored and
  goes last.
- `campaign`: the campaign of the first file.
- `intake`, `quality`, `engines`, `drafters`, `baseline`, `profile`, `screen`, `confirm`, `numerics`, `adopt`: the phases
  ([below](#the-phases-of-the-campaign)).
- `improve`: between `baseline` and `profile`: the loop that looks for more speed, at most 240 minutes
  ([the search](upgrade-rules.md#the-memory-and-the-search-of-an-upgrade)).
- `works`: one real tool call of the adopted model, without `--brain`. Nothing that it finds undoes the installation.
- `brain`: with `--brain`: the check of the model as the brain, and the switch.

It ends in the state `done` when the model is adopted and was tried once. What `next` prints then, such as the search that goes on, is no part of it.
A model that is not installed goes out of the launcher's list, and each campaign gets its `ORE.md`.

### What it asks

`overgear.upgrade.QUESTIONS`. There are at most three answers (`name`: up to five models before the last), and the last always leaves everything as it
is: `Lascia stare, resta il modello di prima`.

- `name`: their words can mean several models, or none. The answers are the models with maker, size and month; the choice is kept
  ([NAMES.json](find.md#namesjson)). For a model that is not out yet: `Aspettalo: ci riprovo ogni giorno`.
- `context`: what they asked does not fit, or nobody publishes their quantization. The answers: the longest context that a file holds, another file,
  or their own although it is slow.
- `disk`: no room beside the 60 GiB that stay free. The answers: `Cancella questi <n> file (<GB>)`, what ended upgrades brought and nobody uses, with
  builds of [clean](machine.md#overgear-clean) when that is not enough; or `Ho fatto spazio io: riprova`.
- `drafter`: two drafters fit the model, and beside both no engine drafts. The answers: `Cancella <folder>/<file> (<GB>)`, one each.
- `abliterated`: no file of the model is abliterated, or every file refuses more requests than the limit. The answers: an abliterated repository of
  another model, the model as it is, or `Aspetta una versione senza rifiuti: ci riprovo ogni giorno`; in the second case the file that refuses the
  fewest.
- `large`: no file stays in the memory of this machine at any context. The answer is yes, although it is slow, with the speed to expect for a mixture
  of experts that is read from the disk.
- `maker-code`: the numbers of an engine that is being written can only be checked with the program of the model's maker. The answers:
  `Sì, sempre, nella scatola chiusa`, or `No, aspetta il motore ufficiale`.
- `power`: the machine went off with a step. The answer lets that step start once more ([Files of the load log](machine.md#files-of-the-load-log)).
- `failed`: a step failed twice, or a rule has nothing left to try. The answer: once more.
- `paused`: they stopped it. The answer: `Continua`.
- `discard`: the upgrade has ended and something is left over: `Cancella i file che non servono (<GB>)`. Its other answer is `Tieni tutto`.
- `waits`: the upgrade waits for something (below). The answer: `Riprova adesso`.

**Their answer** is given with `--answer`: the upgrade, the id of its open question and the number of the answer, from 1. The last one leaves the
upgrade (`stopped`); with any other the job goes on from the step that asked. The last line is for them: `Vado avanti con «<X>».`,
`Lasciato stare: resta il modello di prima.` (`Lasciato stare: il modello resta installato.` when it was installed by then), or for `discard`
`Ho liberato <GB>.`, `Non ho tolto niente.` or `Quei file non c'erano già più.` `Lo spazio ora c'è: non ho cancellato niente.` is said when a yes to a
`disk` finds the room there already.

An answer that is not taken changes nothing, and exits 1 with one line:

- `la domanda è cambiata: guarda quella nuova`: the id is not that of the open question
- `questa domanda ha <n> risposte`
- `quei file ora servono: riprova quando overgear ha finito`: something that the answer would delete is in use by now
- `un modello alla volta: aspetta che finisca, oppure premi Ferma e poi Lascia stare`: `Riprova adesso` beside another upgrade
- `overgear ci sta ancora lavorando: riprova tra qualche secondo`, `overgear si sta già fermando o riprendendo`
- `errore del programma (<what>)`: anything else

**What it deletes** is what the question names, and only for an answer that begins with `Cancella` (`overgear.leftovers.remove`). The list is made
again before the first file goes: when one thing of it is in use by now, or is another file, nothing goes and the question is asked again. The GB of
an answer are what the disk is sure to get back (`overgear.leftovers.frees`): the size of a file, and a fifth of that of a build, because the disk
presses it.

### What it waits for

In the state `waits`, with the sentence in `waits_for`. Its turn, when another upgrade is being made, comes by itself. Everything else has a word
(`wait`) and is tried again by [`--continue`](upgrade-rules.md#an-upgrade-that-is-there), at each start of the PC and every night, or once a day
(`overgear.upgrade.PACE`). They are told when a wait begins and when it is over.

- Once a day: `engine` (an engine that reads the model, is right, and starts), `bump` (a better release than one that lost something), `name` (the
  files of the model, or the model itself), `context` (a file that this machine can use).
- Every time: `site` (Hugging Face answers), `launcher`, `disk` (room), `drafter` (one drafter in place of two), `busy` (another measurement, or
  whoever has the card, is still there after three looks ten minutes apart), `limits` (the clock limits: restart the PC with the normal entry of its
  boot menu).
- `card`: a card that does not answer: only after a restart of the PC.

### The phases of the campaign

`overgear.settle` does what `next` says. A `decide` gets a text that holds the figures and ends with `(upgrade u<N>)`. All of it is read from the
files of the campaign before each command, so a run that was killed goes on.

- `intake`: made with the card held and the launcher's engine stopped, because it judges the engines on the memory that is free.
- `quality`: `refusals`, then `quality` with every finished duel of the file. With more than 10 refusals in 100 the next of `files` gets a campaign of
  its own.
- `engines`: the engines that run it. When none reads the architecture one is moved for it (the step `bump`), once.
- `drafters`: `drafters-vocab` when the report asks for it; for a model with neither a head nor a drafter, the best one that is published.
- `baseline`: the larger steps of a prompt first ([overgear steps](machine.md#overgear-steps)), then the arm with the highest geometric mean of `u2`
  and `u5`. An arm that was disturbed, or off a card with room for it, is left out; when it read faster all the same, it is measured against the
  winner (`baseline-again`).
- `profile`: the three largest costs of a step; skipped with those of the first round of `improve`, when that was made.
- `screen`: on the arm that stands (`arms-input/base.json`), without the knobs that the loop tried.
- `confirm`: the steps of `choose.confirm_steps`, each over the arm that was kept so far: `drafter`; `same`, the changes that cannot change the
  answers; `numbers`, those that the gate has to judge; on strata-nemochonk one step, `bundle`. One that was not kept gives way to its best change
  alone (`<step>-best`), and one that was not evaluated is made once more (`<step>-again`).
- `numerics`: the gate judges the arm that was kept against the one before the first change that can change the answers. When it does not pass, that
  one is adopted, and the text names what is left out. On strata-nemochonk always `ncnumerics`, of the arm that will be adopted.
- `adopt`: right after the card was held; when a message in the chat has started an engine by then, it is tried three times.

`profile`, `screen` and `confirm` are skipped when there is nothing to do. No command gets `--force`, `--rule` or `--no-recipe`, and
`--not-abliterated-ok` has the user's own words or is not there.

**The arm that would be adopted** is read from what has ended: the winner of the baseline, then each comparison of `confirm` that kept its new arm,
and the winners of the loop. When a decision named an arm and the series lead to another one now, the step fails: somebody has to look at what was
measured since. What a person decided stands, but not against a report that does not pass.

**A report that does not pass** counts against the arm that it judged and what was made over it, until a report passes the whole: the last arm that
passed, or the one before the change, is adopted. A trial with limits of its own (`limits_changed`) is no verdict.

**A model that repeats itself without end** in every arm of the baseline gives way to the next file. After the last one the upgrade waits for a newer
release when `llama-next` alone reads the architecture, and ends `failed` when another engine reads it too.

**A rule that decides in their place** is kept in `rules` for the report, for example: an open clue is passed with `--despite` and named; with no
original that can be read nothing scores the files, and the largest that fits is taken; the shorter context is taken when the longest holds no file of
4 bits or more. What the rules of a phase do not settle has [a rule of its own](upgrade-rules.md#the-rules-in-place-of-a-question).

On a page ([`FIREMINE_PRESS_LOG`](../REFERENCE.md#environment-and-paths)) some refusals speak of what they see there.

## overgear upgrade-run

```
scripts/overgear upgrade-run <uN>
```

The job of `upgrade` and of whatever goes on with one: it goes on from `UPGRADE.json` until the upgrade ends, waits, asks or is paused. One runner at
a time: a second is refused (`upgrade <uN> is run by another process: ...`). It ends the command that a killed runner left running, but waits for an
installation (`overgear.pause.adopts`); anything else has `overgear.upgrade.STOP_S` (180 s) to unwind. A step that fails is made once more after two
minutes, and then it is the question `failed`; the whole error is in `DIARIO.md`. Exit code 0; 6 when it is paused; 1 for an upgrade that is not there
or is being run; 143 for a SIGTERM that is no pause: `--continue` or `--resume` goes on with it.

## overgear upgrade-wait

```
scripts/overgear upgrade-wait <uN> <job> [--max-minutes N]
```

`wait` for the job of an upgrade: prints its log as it arrives and, when it ends, `job <job> <state>: exit code N`. It returns the job's exit code, or
124 when `--max-minutes` (default 30) ran out: the job still runs, and `wait again: ...` is the last line.

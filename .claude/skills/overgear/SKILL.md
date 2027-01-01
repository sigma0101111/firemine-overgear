---
name: overgear
description: Install a new model on this machine at maximum tok/s with overgear, firemine's deterministic speed campaigns. Use when the user asks to add or install a model ("add X", "install X at Y with context Z", aggiungi, installa, installare, nuovo modello, "aggiornati a X"), to make a model overgear's brain ("mettilo come motore overgear", "usalo come cervello di overgear"), how far an installation is ("a che punto è?"), says stop or go on to overgear (ferma, continua), wants more tok/s (maxare, massimizzare), names overgear, asks "is this true?" of a model, quant or claim found online (a novelty check), asks for speed from an engine's upstream, its pull requests or a model's profile (a research night), asks "is everything up to date?" ("è tutto aggiornato?", aggiornalo), or says that an engine has a new release ("e uscito il nuovo aggiornamento" of llama.cpp or Strata: a pin bump).
---

# overgear

overgear brings one model to full speed on this machine: a program of deterministic functions (`overgear/`, no model inside) and the documents in
`overgear/docs/`. The program takes a model from its name to the chat by itself; you start it, and tell the user what it says. It speaks Italian to
the user: when their language is another, translate its sentences, and leave commands, names and numbers as they are.

## What the user says, and what you run

Find the user's sentence in this table and run its command from the root of the repository, as it is written: `<X>` is the name of the model in their
own words, `<Y>` the quantization, `<Z>` the context. Leave `--quant` out when they said no quantization, and `--context` when they said no context:
the program chooses. Never add one of yours, and never search, download or measure anything before: the program does it.

| The user says | Run |
|---|---|
| "aggiungi X", "installa X", "prova X", "add X", "install X", "try X" | `scripts/overgear upgrade "<X>"` |
| "installa X a Y con contesto Z", "install X at Y with context Z" | `scripts/overgear upgrade "<X>" --quant <Y> --context <Z>` |
| "aggiungi X e mettilo come motore overgear", "aggiornati a X", "add X and make it the brain", "move to X" | `scripts/overgear upgrade "<X>" --brain` |
| "mettilo come motore overgear", "usalo come cervello di overgear", "make it the brain" (the model that was installed last) | `scripts/overgear brain set` |
| "usa X come cervello di overgear", "use X as the brain" (X is installed already) | `scripts/overgear brain set "<X>"` |
| "a che punto è?", "ha finito?", "how far is it?", "has it finished?" | `scripts/overgear upgrade --show` |
| "ferma", "mi serve la scheda video", "stop", "I need the graphics card" | `scripts/overgear pause` |
| "continua", "riprendi", "go on", "resume" | `scripts/overgear resume` |
| "falla andare più veloce", "make it faster" (of an installed model) | `scripts/overgear improve <slug>` |
| "aggiornalo", "è tutto aggiornato?", "update it", "is everything up to date?" | `scripts/overgear outdated`, then the command of its `next` line |
| "è uscito il nuovo aggiornamento", "there is a new release" (of llama.cpp or Strata) | `scripts/overgear bump new <family>`, then [the road of a bump](../../../overgear/docs/procedure/bump.md) |
| "il motore non parte più", "sistema il motore", "the engine does not start any more", "repair the engine" (after an update of the PC) | `scripts/overgear mend` |
| "ci sono motori nuovi per X?", "altri come lo fanno girare X?", "are there new engines for X?", "how do others run X?" | `scripts/overgear strangers "<X>"` |
| "quante ore ci ha messo?", "how many hours did it take?" | `scripts/overgear hours <slug>` |
| "quanti punteggi hanno i nostri modelli?", "com'è messo X in classifica?", "how do our models score?", "where does X stand?" | `scripts/overgear board`, `scripts/overgear board "<X>"` |

The context is a number of tokens: 128k is 131072, 256k is 262144, 512k is 524288, 1M (un milione) is 1048576. A path of a file, or the address of a
page of Hugging Face, goes in the place of `<X>` as it is.

## After `upgrade`

The command searches for a minute, prints in Italian what it found (the model, the GB to download, the GB that stay free) and goes on as a job of many
hours. Tell the user those lines, then look at the last ones:

- `next: scripts/overgear upgrade-wait <uN> <job>`: it works. **Do not run it**, and do nothing else: no step of the upgrade is yours, and each
  request of yours while it runs loads you on the card beside it. Say that it goes on alone, that a notice on the desktop tells them the end and each
  question, and that `scripts/overgear upgrade --show` says how it is. Then end.
- `Per rispondere: scripts/overgear upgrade --answer <uN> <question id> <numero>`: it asks them something. Show them the question and all its numbered
  answers as they are printed, wait for the number that they pick, and run that command with their number in the place of `<numero>`. The choice is
  theirs and never yours, also when one answer looks obvious: one that begins with `Cancella` deletes the files that the question names. When the
  question is not on the screen any more, `scripts/overgear upgrade --show` prints it again.
- `Aspetto ...` in what it prints: something outside the program is missing (a release, room on the disk, the launcher). Tell them the sentence. The
  program tries again by itself every day.
- `overgear: ...` alone: the command refused and nothing was started. Tell them the line; when it says what to write in another way, write it so.

`brain set` is the same: it starts a job that begins a minute later, so tell them that it started and end. What the documents call driving a campaign
by hand (`new`, `next`, `decide`) is for when the user asks for it, or for a campaign that is under way without an upgrade: the items below.

## The contract

1. The model file X, its quantization Y and the context Z are fixed: no arm, knob or adopted configuration changes one, and overgear refuses one that
   does.
2. The objective is the maximum tok/s within X, Y and Z: decode first, on prompts that the engine has not seen, then prompt reading.
3. Every number comes from overgear's series under the GPU lock: never a gain from one run, never a slowdown called noise.
4. The user's sentence is the yes to install X. `adopt` ends it with one local commit, and `clues land` and the other commands of [the
   contract](../../../overgear/docs/README.md#the-contract) make theirs; every other commit, every push and every deletion needs its own yes, and
   nothing is pushed.
5. The campaign ends with X in the launcher at its winning configuration, calibrated, with its record in `docs/amd-rdna3.md`.

## What the table does not settle

Work from the root of the repository, and open the one file that is named. The map of all of them is `overgear/docs/README.md`.

- **A campaign driven by hand**, when the user asks for it or one is under way without an upgrade. If they gave a name,
  `scripts/overgear find <name> "<model name>"` lists the published files and `scripts/overgear fetch <name> <repo> <quant>` brings one, after you
  told them the disk and the time it takes; then `scripts/overgear duel` scores it, at the hours that they give (you run it in mode 1, with
  `duel-wait` in the background; Claude does in mode 2): `overgear/docs/procedure/find.md`. If they gave a path, the campaign starts there:

  ```bash
  scripts/overgear new /path/to/model.gguf --quant Q8_0 --context 131072
  ```

  Then run what `scripts/overgear next <slug>` prints, follow the file of that phase (`overgear/docs/PROCEDURE.md` has the list), write the plan and
  the decision in `PIANO.md`, and repeat. A line with `<...>` in it is a template; one that begins with `stopped by the user` is no command: start
  nothing and end. Every GPU command is a detached job: wait for it with `scripts/overgear wait <slug> <job>`, started with `run_in_background`.
- **"Is this true?"** about something found online is a novelty check: `overgear/docs/procedure/novelty.md`.
- **A new release of an engine** ("e uscito il nuovo aggiornamento"), a model whose architecture no pin reads, and the merges that a `SCOUT.md` lists
  are a pin bump: `scripts/overgear bump new llama`, `scripts/overgear bump new llama-next`, `scripts/overgear bump new strata` or
  `scripts/overgear bump new strata-q4`, then `bump run` (wait with `bump wait <pN> <jN>`; a final job that failed is repaired with
  `bump repair <pN> --flavour <build>`), `bump adopt` and `bump commit`. The hours of the card and the adoption are theirs to say; `bump undo <pN>`
  takes it back: `overgear/docs/procedure/bump.md`.
- **Speed from an engine's upstream or from a model's profile** is a research night: `scripts/overgear scout <family>`, read `SCOUT.md`,
  `scripts/overgear scout make <sN> --model <id>`; for a model that has a profile, `scripts/overgear families <slug>` and its `--make`. Tell them the
  `scripts/overgear batch run <id>` that they print: it holds the card for hours and starts when they say. The jobs are the brain's alone, unless
  their configuration lists Claude too, which counts against their Claude usage: add `--driver local` for a night with no Claude.
  `overgear/docs/procedure/night.md`.
- **A pull request that is still open** (`scripts/overgear prscout <family> --arch <arch>` ranks them) is built and run only after a static security
  review of that exact commit and their yes: `overgear/docs/procedure/upstream.md`.
- **An installed model faster** ("falla andare più veloce", "continua finché non otteniamo più upgrade") is one job of up to 480 minutes, and `--stop`
  ends it after its step. It adopts nothing: follow the commands that its `IMPROVE.md` ends with. `overgear/docs/procedure/improve.md`.
- **A change to an engine's source**, and what the local brain can do, are code jobs and exams: `overgear/docs/procedure/code-jobs.md`.
- **An open clue**: `scripts/overgear clues list --open`; `scripts/overgear clues fix <id>` makes a code job and its batch;
  `scripts/overgear batch run <id>` runs it, when they give the hours; read the change with `scripts/overgear code diff <cN>` beside what the clue
  says; `scripts/overgear clues land <cN> --reviewed "<who read it>: <what they saw>"` commits it. When you wrote the change you are not its reader:
  `scripts/overgear review <cN>` has a fresh session read it, and `--by-review` takes the place of `--reviewed`. Tell them the line that begins with
  `Corretto il`; `scripts/overgear clues undo <id>` takes it back. `overgear/docs/procedure/clues.md`.
- **What earlier campaigns learned** is used by itself (`screen` and `families` leave out what was measured slower, and say so):
  `overgear/docs/procedure/cookbook.md`.
- **A change to overgear itself**: `overgear/docs/MAINTAIN.md`.

Never `pkill -f` or `pgrep -f`, and do no other work on the machine while a job runs. A symptom that you do not know is looked up in
`overgear/docs/PITFALLS.md`; a failure that no document explains is the user's: stop and ask.

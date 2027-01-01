# overgear

overgear brings one language model to full speed on this machine, the same way every time. It is a program of deterministic functions (`overgear/`,
with no model inside) and these documents. The program does the work by itself. Who starts it is the driver: you, at a shell, or an agent that you
talk to (Claude Code on Claude, or on the local model that is overgear's brain), which runs the command and tells you what it says. These documents
are the one authority for overgear. Where they say "the user" they mean the person whose machine this is.

You need one page at a time: find your task in [the map](#to-do-this-read-that), open that file, and leave the others closed.

## What the user says, and what to run

The left column is what a person says to an agent, in Italian or in English; the right one is the command, which you can as well type yourself. Run it
from the root of the repository. `<X>` is the model in the user's own words, `<Y>` the quantization, `<Z>` the context in tokens (128k is 131072, 512k
is 524288, 1M is 1048576). Leave out `--quant` and `--context` when the user did not say them, and search or download nothing before: the program does
it. What the program prints for the user is in Italian: an agent repeats it in the user's language.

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
| "è uscito il nuovo aggiornamento", "there is a new release" (of llama.cpp or Strata) | `scripts/overgear bump new <family>` |
| "il motore non parte più", "sistema il motore", "the engine does not start any more", "repair the engine" (after an update of the PC) | `scripts/overgear mend` |
| "ci sono motori nuovi per X?", "altri come lo fanno girare X?", "are there new engines for X?", "how do others run X?" | `scripts/overgear strangers "<X>"` |
| "quante ore ci ha messo?", "how many hours did it take?" | `scripts/overgear hours <slug>` |
| "quanti punteggi hanno i nostri modelli?", "com'è messo X in classifica?", "how do our models score?", "where does X stand?" | `scripts/overgear board`, `scripts/overgear board "<X>"` |

An upgrade goes on for hours as a job of its own, and asks the user only what is theirs to decide. While it runs, no step is the driver's: start
nothing beside it.

## The contract

1. **X, Y and Z are fixed.** Every arm and every adopted configuration keeps the model file X, its quantization Y and the context Z. An arm that would
   change one is refused before anything starts (`overgear.arms.check_invariants`).
2. **The objective is the maximum tok/s within X, Y and Z.** Decode comes first, judged on prose and code prompts that the engine has not seen (`u2`,
   `u5`); then prompt reading (`w4.read`). A change is kept only when a series says "faster" on one of these and "slower" on none.
3. **The user's sentence is the yes to install X.** The campaign ends with X in the launcher at its winning configuration, calibrated, and with its
   record in [amd-rdna3.md](../../docs/amd-rdna3.md).
4. **The local commits of overgear need no further yes**, since the sentence that asked for the work covers them: `adopt`, `bump commit`, `bump undo`,
   `clues land`, `clues close`, `clues undo`, `cookbook learn`, `brain set`, `arch land` and `upgrade` each commit what they made and nothing else.
   Every other commit, every push and every deletion needs its own yes, and nothing is ever pushed.
5. **A campaign stops** when its screen leaves no survivor, when the candidates run out, or at the time budget that the user gave.

## The ten phases

`upgrade` runs them by itself. By hand, `scripts/overgear next <slug>` prints the command of the next one, and `decide` or `skip` closes it with a
written reason.

| Phase | What it settles |
|---|---|
| [1 intake](procedure/01-intake.md) | what the file is, its hash, and what each engine can do with it |
| [2 quality](procedure/02-quality.md) | how often it refuses, and how far it is from the original (KL) |
| [3 engines](procedure/03-engines.md) | which engine, at its pinned commit, runs it |
| [4 drafters](procedure/04-drafters.md) | what it can draft with |
| [5 baseline](procedure/05-baseline.md) | the speed of every engine that runs it, as the launcher would start it |
| [6 profile](procedure/06-profile.md) | where the time of a decode step goes |
| [7 screen](procedure/07-screen.md) | one arm for each knob that applies: which may be faster |
| [8 confirm](procedure/08-confirm.md) | old against new, A-B-B-A: the verdict |
| [9 numerics](procedure/09-numerics.md) | whether a change that alters the answers is still the model |
| [10 adopt](procedure/10-adopt.md) | the start in the launcher, the calibration, the record, one local commit |

## To do this, read that

| To | Read |
|---|---|
| drive a campaign by hand, or take one up | [PROCEDURE.md](PROCEDURE.md), then the file of the phase |
| get a model's file from its name | [procedure/find.md](procedure/find.md) |
| answer "is this true?" about a published file | [procedure/novelty.md](procedure/novelty.md) |
| make an installed model faster | [procedure/improve.md](procedure/improve.md); one idea alone: [procedure/explore.md](procedure/explore.md) |
| move an engine to a new release | [procedure/bump.md](procedure/bump.md) |
| mend an engine that does not start after an update | [procedure/mend.md](procedure/mend.md) |
| look for speed in upstream, pull requests or other engines | [procedure/night.md](procedure/night.md), [procedure/upstream.md](procedure/upstream.md) |
| change an engine's source, or examine the brain | [procedure/code-jobs.md](procedure/code-jobs.md) |
| run a model that no engine reads | [procedure/written-engines.md](procedure/written-engines.md) |
| settle an open clue | [procedure/clues.md](procedure/clues.md) |
| use what earlier campaigns learned | [procedure/cookbook.md](procedure/cookbook.md) |
| know the hours of the card, what the PC can do, why it went off | [procedure/hours-and-machine.md](procedure/hours-and-machine.md) |
| know how a driver works, pauses, resumes after a crash | [MODES.md](MODES.md) |
| look up a command, an option, a file or a key | [REFERENCE.md](REFERENCE.md), the index |
| know why something is refused, or a limit | [RULES.md](RULES.md) |
| recognise a symptom | [PITFALLS.md](PITFALLS.md) |
| learn how speed was found before | [LESSONS.md](LESSONS.md) |
| see what an arm may change | `scripts/overgear knobs`; the whole catalog is [KNOBS.md](KNOBS.md) (generated, never edited) |
| change overgear itself | [MAINTAIN.md](MAINTAIN.md); what each module does: [CODE-MAP.md](CODE-MAP.md) |

## Before the first command

- Do nothing else on this machine while a job runs: decoding waits for the CPU, and the disk holds the models.
- Never `pkill -f` or `pgrep -f`, no `sudo`, no restart of the launcher. Name a model by its path, never by the newest file of a folder.
- A number comes from overgear's series under the GPU lock. One run is no gain, and a slowdown is not noise.
- When a failure is in none of these documents, stop and ask the user.

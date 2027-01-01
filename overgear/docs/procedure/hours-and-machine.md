# The hours of the card and the machine

## The hours of a campaign

After a campaign, or when the user asks where the time went:

```bash
scripts/overgear hours <slug>
scripts/overgear hours <slug> --against <slug>
```

It writes `ORE.md` and prints it, with no GPU ([overgear hours](../reference/night.md#overgear-hours)). Tell the user its Italian line as it is:
`In tutto 5,1 ore di GPU; la voce più lunga è quality, 33 %.` The rows are the phases, then `improve` (the loop that looks for more speed) and
`by hand` (steps that no phase asked for). Look at the longest row first. A row with `cut` holds a step that a kill or a power-off ended.

**Never call fewer minutes a saving before you have read the arms.** Minutes follow the speed of the model: a campaign of a 2B model took 72.5 minutes
and one of a 30B 308.1. With `--against` a second table shares each difference out: `how many` arms ran, `how long` one took (the model's speed), and
`the rest`. What a rule spared is in the column `spared`.

What the program leaves out by itself, and how to measure it all the same:

| Left out | To measure it |
|---|---|
| The rest of an exploration after a whole workload more than 6 % under the base: it can be `better` no more | `confirm`, which always runs whole, or `explore ... --workloads cc` |
| The refusals of a file that another campaign counted (`taken from campaign <slug> (<when>), which counted the same file`) | `scripts/overgear refusals <slug> --again "<why>"` |
| The arms of a series after the one that failed, when no verdict can come from them (`not run: ...`) | Correct the arm at fault and run the series again |
| The rest of an answer that cannot be a refusal any more | Nothing: the count is the same |
| The other workloads of `<arm>-conc` in a profile: every decode step repeats the same intervals | `scripts/overgear profile <slug> --arm <arm.json> --workloads <name>` |
| The reference of `numerics` or a duel that another plan made (`the reference's files are those of <directory>: the same model, prompts and tool`) | Nothing: the files are the same, by hash |

None of these changes a verdict: a word always comes from arms that ran whole, side by side. When the user wants a speed and not only "faster",
`confirm ... --target u2=100` says it before the series, and the result says whether it was reached.

## What this machine can do

What it does: measures how fast the RAM, the card's memory and the PCIe link are, so that "this step has room" is judged against a floor of this
machine ([overgear machine](../reference/machine.md#overgear-machine)). It is measured again only when the kernel, the BIOS, the memory or a measuring
program changes. It stops the launcher's engine for about a minute and takes 3 GB of RAM; not while a series runs.

```bash
scripts/overgear machine            # reads the file of this boot configuration, or measures it
scripts/overgear machine --again    # measures anew
```

**Checks.** The RAM at 12 threads is within a few percent of 74.4 GB/s, and the card's memory at 900 GB/s or a little less (890 with the clock limited
to 2,500 MHz). A figure far from them is a machine in another state: an engine or a browser holds memory. Measure again before you believe a floor. A
figure that stays lower than what an engine reads at is the program's fault, and the clue `machine-figure` says so ([Clues of a campaign](clues.md)).

**If it fails.**

- `overgear: the machine is measured on a free card: card not free after <n> s: ...`: `scripts/firemine stop`, or wait for the job that holds it. With
  pictures or clips in the launcher's queue the stop holds them until the user presses "Riprendi": say so.
- `overgear: the RAM test takes 3 GB and needs at least 8 GiB of RAM available: ...`: stop what holds the memory.
- `overgear: <path> is not a machine file ...`: `scripts/overgear machine --again` writes it anew.

## After the machine went off

The reference PC went off under load three times in two days, with no message in the journal. Since then the clocks of its card and its processor are
limited (`scripts/gpu-stability.sh`), every use of the GPU keeps a log of the last seconds, and the first command after a boot looks for a stop with
no shutdown ([Files of the load log](../reference/machine.md#files-of-the-load-log)). **Never write that the cause is known**: the record says what
ran and what the machine was doing, not why.

**When you see it.** A command stops with `overgear: the machine went off at <time> ... with this step under way: <step>`, or
`the machine went off twice within 24 hours`. `scripts/overgear machine` lists the stops.

1. Read the sentence and the record that it names (`<lab>/power/OFF.jsonl`). Tell the user when it went off, what was running and the last figures;
   not why.
2. **Do not pass the flag to see what happens.** `scripts/overgear --after-power-off <the command>` lets one start of that step go. It is the user's
   word, or yours with the user's yes after the clocks or the cap were lowered (`scripts/gpu-stability.sh`). After two power-offs in a day no step
   takes the GPU without it. A loop never passes it by itself.
3. A step that the sentence does not name runs as before. A stop that is `unknown` stops nothing, and an orderly reboot is never recorded.
4. The flag is for one start: when it goes off again, it is needed again. Write each stop and each use in `PIANO.md`.
5. **An adoption that was cut** left a model that can be used. `next` prints the `adopt` that carries it to its end ([phase 10](10-adopt.md)).

**`Il limite di 2500 MHz della scheda video, messo contro gli spegnimenti, non è attivo ...`** (or that of the processor): no step takes the GPU until
it is. The sentence says all that the user has to do: restart the PC with the normal entry of the boot menu; if it is still missing, the command of
the sentence, and another restart. The flag does not pass it, and changing `/etc/firemine/gpu-stability.conf` to go on is not a way out. When
`scripts/overgear machine` says `both in force`, run the same command again.

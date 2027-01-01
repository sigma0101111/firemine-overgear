# The machine, the memory and the disk

## overgear machine

```
scripts/overgear machine [--again]
```

What this PC can do (`overgear.machine`): the bandwidths, the rate of the matrix units and the price of a launch, from which every floor of an
engine's step is made. A floor that is not made from a figure measured here is not stated.

It reads the **key** of this boot configuration (kernel, BIOS, CPU, RAM and its modules) and prints the file of that key when it is there. When it is
not, or with `--again`, it measures everything inside a GPU hold (a minute in the foreground; the launcher's engine is stopped) and writes the file
whole:

- **RAM read** at 8, 12 and 16 threads (`overgear/native/membw.cpp`; it needs 8 GiB available).
- **VRAM read and the PCIe link** (`overgear/native/vram.cpp`). The first must be the most that the card gives: a product of an engine that reads
  faster is the clue `machine-figure` ([overgear clues](clues.md#overgear-clues)).
- **bf16 products on the matrix units** (`overgear/native/matrix.cpp`, gfx11 only): what a simple tiled kernel reaches with its operands in the
  caches. It is not the peak on paper nor the rate of a library's kernel, so `findings` takes the rate of the trunk's own products when that is
  higher.
- **The price of a launch** (`overgear/native/gap.cpp`): from the end of a small kernel to the begin of the next, on the card.
- **The instruction sets** of the CPU that matter (`ISA_THAT_MATTER`).

The programs check their own results before they time anything. One that cannot be built or that fails is no error of the command: its figures are
`null` with the reason in a note. A file that lacks a key, or that a program gave which has changed since, is measured again, and so is a machine
whose boot configuration changed. A memory speed that was changed inside the same BIOS version is not seen: use `--again`.

It prints the key, the figures, the clock limits against the power-offs (`clock limits: card 2500 MHz, processor 4300 MHz, both in force`, or the
user's sentence for one that is missing), what overgear has seen of the machine going off (`power-offs: none seen (<file>)`, or the last ten), and
`file: <path>`. Exit code 0, 1 for what cannot be done (a card that is not free, too little RAM), 2 for a mistake in the command line.

## Files of the machine

`<lab root>/machine/<sha256 of the key>.json`, one for each boot configuration; `<lab root>/machine/bin/` has the programs. Its keys
(`overgear.machine.FIELDS`):

- `key`: `kernel`, `bios_version`, `bios_date`, `cpu_model`, `mem_total_kib`, `spd_part` (the part number of each module).
- `cpu_isa`. `ram_read_gbps`: `{"8": GB/s, "12": GB/s, "16": GB/s}`, with `ram_note` when it is `null`.
- `vram_read_gbps`, `pcie_h2d_gbps`, `launch_gap_us` (microseconds), with `gpu_note`; `matrix_tflops`, with `matrix_note`.
- `program_hashes`: the source of each program that gave the figures.
- `at`: when they were measured. `replaced`: `null`, or `file`, `at` and `why`: the file whose place this one took.

`<lab root>/machine/kernels/<key>.json`: how fast the processor's kernels of one build of llama.cpp read the packed types of a model's experts,
against the RAM (`overgear.cpukernels`, `overgear/native/vecdot.cpp`; the finding `cpu-kernel`). `overgear improve` makes it for a start with experts
in RAM, in a hold of its own of a few seconds. Its keys:

- `threads`, `at`, and `read`: the GB/s of the plain read, with nothing to compute, in the same minute.
- `types`: `{type: GB/s}`, `null` for a type that could not be measured, with its reason in `why`.

On this machine (2026-12-30, 12 threads, the pinned build) IQ3_S reads 75 %, IQ3_XXS 81 % and IQ2_S 93 % of what the RAM gives; at 16 threads 91 %, 94
% and 97 %. Q4_0, IQ4_NL, Q4_K, Q6_K, Q8_0 and MXFP4 read as fast as the RAM at both.

## overgear memfit

```
scripts/overgear memfit <model> --engine <engine> [--context <tokens> ...]
```

What a model holds of the card, measured with real starts, so that its context is sized by them and not by a formula (`overgear.memfit`). `<model>` is
a registered id, or the path of a GGUF, which is then registered; `<engine>` is one of llama.cpp. `--context` (repeatable, from 4,096 tokens): the
contexts that are wanted, of which the longest is tried; default: what the model was trained for, up to 1,048,576, and 524,288.

One GPU hold covers all the starts, about ten minutes. Each is the launcher's own start at another context, without the expert cache; it reads the
beginning of a long text and answers 32 tokens. It **holds** when it answers, when 256 MiB of the card are still free, and when nothing that the
engine asked of the card is in the PC's memory: a Vulkan engine that finds no room gets no error, its buffer goes to the PC's memory.

1. **Two short starts**, at 65,536 and 131,072 tokens or less. The difference is what a token costs; the rest is there whatever the context. One that
   finds no room is made again with more layers of experts in the RAM, then at half the context, down to 16,384 tokens.
2. **A third start** proves the longest context that is wanted, or the longest that the first two leave room for. Without room it is made again at a
   sixteenth less, three times in all.

The figures go into `MEMFIT.json` and then into the launcher's registry, and its rows of the model on that engine count with them from then on
([Measured memory](../../../docs/multi-engine.md#measured-memory)). **Nothing is measured**, and the registry stays as it was, when a start ends for
another reason than the room, when the card does not hold the shortest contexts, or for a dense model that does not fit whole. An engine that ends by
itself before it was ready does not load the file: `loads` is false.

It prints a line for each start, the figures and `file: <path>`. Exit code 0 when the memory was measured, 5 when nothing was
(`nothing was measured: <why>`), 1 for a refusal or an error (an engine that is not llama.cpp's, a model with an indexer, a card that another program
keeps for 300 s): the same command measures from the beginning. `overgear.memfit.needed` says which models have to be measured.

## overgear steps

```
scripts/overgear steps <model> --engine <engine> --context <tokens> [--drafter mtp|dflash2|dspark|none]
```

In how large steps a prompt can be read while the context in use is short (`overgear.steps`; what the launcher does with them:
[Measured steps](../../../docs/multi-engine.md#measured-steps)). `<engine>` is `llama-vulkan` or `llama-hip`, which have firemine's patches;
`--context` is that of the start whose compute buffers are the room. The start drafts with what the launcher chooses, or with `--drafter`: the buffers
hold what a drafter file reads of the model, so what was measured with one says nothing of a start with another.

One GPU hold covers all the starts, and none loads the model: llama-server says at `-lv 4` how much its buffers would take before it allocates them,
and the command stops it there. It asks the start as it is, then twice and four times the micro-batch (up to 2,048 tokens) with as many cells as fit
in the same room, then the start with all the steps.

It prints `<model> on <engine> at <tokens> tokens: 1024:<cells>,2048:<cells> (<MiB> MiB reserved, <n> starts)` or `no larger step fits`, and writes
[STEPS.json](#stepsjson) and the registry. Exit code 0 also when no step fits, 1 for a refusal or an error.

`overgear.steps.needed` says whether a start is to be measured, and an install does it by itself:

- a start that **keeps experts in the RAM** gets its steps from the launcher as soon as the registry has them, so they are measured before anything
  else of that start, before `baseline`: measured later they would change the start under its series;
- for **any other start** they are an arm (the knob `short_ubatch`), measured before the screen and by the loop of
  [improve](improve.md#overgear-improve).

## Files of a memory measure

`<lab root>/memory/m<N>/`, one directory for each run of `memfit` or `steps`: the record below, and for `memfit` one directory `s<n>-<context>/` for
each start, with the files of an arm. A `memfit` directory without its record is of a run that was cut: the registry has nothing of it.

### MEMFIT.json

- `schema` (1), `id`, `model`, `engine`, `contexts` (those that were wanted, the longest first).
- `starts`: for each: `context` (that the engine served), `arm` (its directory), `ready`, `held_bytes` (the most that the card held, less what it held
  before), `weights_bytes` (the weights on the card), `spilled` (a part went to the PC's memory) and `why` (what kept it from holding, or `null`).
- `figures`: what the registry was given, or `null`: `kv_bytes`, `ubatch`, `draft_ubatch`, `drafter`, `context_bytes_per_token`,
  `beside_weights_bytes`, `holds` (`context`, `vram_bytes`), `of`, `build`, `at` ([Measured memory](../../../docs/multi-engine.md#measured-memory)).
- `loads`: `false` when the engine does not load the file. `why`: why nothing was measured, or `null`.

### STEPS.json

- `schema` (1), `id`, `model`, `engine`. `figures`: what the registry was given ([Measured steps](../../../docs/multi-engine.md#measured-steps)).
- `readings`: for each start: `step` (its micro-batch), `cells` (its context), `short_ubatch` (the larger steps that it was given), `context_mib` and
  `compute_mib` (what its K/V cache and its compute buffers would take).

## Files of the load log

This PC has gone off by itself at the step from idle to full load, with no message in any log, and the cause is not proved. `overgear.powerlog` keeps
in `<lab root>/power/` what is needed to see it, and does not walk into it again.

- `<8 characters of the boot id>.log`: the load log of one boot. Every GPU hold, and every long step of the CPU, writes a line every 2 s, on the disk
  at once: `<ISO time> gpu_w 170 junc 59 mem 70 sclk 1911 busy 99 cpu_c 96 cpu_mhz 5177 load 14.96`. Lines that begin with `# ` are markers with a
  JSON object: `# boot` (`boot_id`, `kernel`, `at`), `# begin` (`at`, `pid`, `step`: the reason of the hold, `campaign`, `job`, `state`: the machine's
  settings, `gpu`: false for a step of the CPU) and `# end` (`at`, `pid`). The newest 30 files stay.
- `OFF.jsonl`: one line for each stop that was found: `id`, `at`, `at_from` (`load log`, `journal` or `job record`), `found`, `boot_id`, `verdict`
  (`power-off` or `unknown`), `campaign`, `job`, `job_file`, `command`, `step`, `ended` (how it was told, in a sentence), `load_log` (the last five
  lines) and `machine_state`.
- `AFTER.jsonl`: each use of a person's word: `at`, `step`, `clears` (the records that it let go). `CHECKED.jsonl`: each old boot that was looked at,
  once (`boot_id`, `at`, `verdict`, `records`). `LOCK`: held by whoever writes.

**How a power-off is told** (`overgear.powerlog.examine`, before every hold and by `scripts/overgear machine`): something of overgear was under way
when an old boot ended (a `# begin` with no `# end`, or a job that still says `running`), and two signs say that nobody asked for the end:

- **wtmp** (the surer one): no `shutdown` record between that boot and the next;
- **the journal** of that boot: none of the lines of an orderly end. Its silence alone is weak.

Both, or wtmp with a journal that is gone, make a **power-off**. When the two disagree, or wtmp cannot be read, the stop is **unknown**: it is shown
and stops nothing. The user gets one notice: `Il PC si è spento da solo alle 15:30, mentre overgear lavorava.`

**What it changes** (`overgear.powerlog.guard`): a hold is refused (`overgear.powerlog.PowerOffError`, exit code 1) when a power-off that no person
has let go has the same `step`, so no loop starts it again by itself; and any hold is refused after two power-offs within 24 hours.
**`scripts/overgear --after-power-off <command>`** lets one start go, and clears those records. The flag is a person's: no loop of overgear passes it.

**A clock limit that is missing** refuses every hold (`overgear.powerlog.LimitsError`; `firemine.limits`), and the flag does not pass it. The limits
are those that `scripts/gpu-stability.sh install` was given, in `/etc/firemine/gpu-stability.conf`; what is in force is read from sysfs at each hold.
What cannot be read stops nothing. The sentence is the user's and has the way back:
`Il limite di 2500 MHz della scheda video, messo contro gli spegnimenti, non è attivo (adesso: nessun limite). Riavvia il PC e scegli la voce normale nel menu di avvio. ...`

## overgear clean

```
scripts/overgear clean
scripts/overgear clean --yes <lN>
```

The builds of the lab that nobody uses any more (`overgear.leftovers`): trees of variants and code jobs, and what was compiled from them. `clean`
lists them with their GB and deletes nothing. `clean --yes <lN>` removes the last list that it showed, by its name, and nothing else. **It deletes no
model file.** The list is for the user, and the yes is theirs. Do not run it while a job measures: it reads and deletes many files.

- **A build in use is not listed**: one of the last 7 days (`overgear.leftovers.KEEP_DAYS`), and one that an exam, a recipe, the launcher, an open
  batch, bump, code job or campaign, or a build in use names.
- **A build that cannot be judged is not listed either**: a record that cannot be read, or a tree whose change nobody saved and git cannot tell. When
  a record that names builds cannot be read, nothing at all is listed: `overgear: non riesco a leggere <file>: finché è così non tolgo niente`.
- **What goes** is `tree/` and the build. `build.log`, `VARIANT.json` (with `cleaned` and `change`) and `change.patch`, what the tree changed over its
  base, stay. A cleaned variant cannot run: `variant <id> was cleaned on <date>: its change is in <path>, build it again`.
- **`--yes` judges each build again just before it goes.** One that came into use since stays:
  `Resta <home>: serve al gruppo di prove b12, che non è finito`. A name is used once: `overgear: la lista è cambiata: guarda quella nuova con clean`.
- **Output**: `<home>: 0,9 GB` for each build, the sum and `next: scripts/overgear clean --yes <lN>`, or `Non c'è niente da togliere.`; with `--yes`,
  `Tolta <home>: 0,9 GB` for each, and `Ho liberato 12,3 GB.`
- `<lab root>/CLEAN.json` is the last list: `id` (`l1`, `l2`, ...), `at` and `items` (`kind`, `path`, `bytes`, `mtime_ns`, and `why` for one that
  stayed).
- Exit code 0 for a list and for a removal, 1 for an error and in a process that `exec` started.

# Written engines

## overgear arch

```
scripts/overgear arch new <owner/name>
scripts/overgear arch run <aN> [--quant Q] [--context N] [--until STEP] [--official-only]
scripts/overgear arch land <aN>
scripts/overgear arch show [<aN>]
scripts/overgear arch exam [NAME ...] [--no-brain]
```

Writes the support of an engine for a model whose architecture none reads, and makes a file that runs here from its maker's weights
(`overgear.archs`). The engine is `llama-fm`: one general graph that keys of the file steer, so most models need a table and no code. A repository has
one job, `<lab root>/archs/a<N>/`. The road is [Writing an engine](../procedure/written-engines.md).

`run` makes the steps that do not stand, in order, prints the user's sentence for each, and ends at the first that is not done:

- `look`: is the model made of parts that the general graph knows? Only names and shapes of the weights are read. It waits for a new kind of memory,
  or two unknown parts.
- `maker`: the reference's numbers on two tiny models with random weights, in a closed box: the maker's program with the user's yes, else the
  official class. It waits when neither runs.
- `table`: the table that steers graph and converter. A program tries values; what it does not find is asked to the brain. The judge says whether both
  tiny models are right. It waits when they are not, or when a part of its own has to enter the engine first (`arch land`).
- `text`: the tokens of whole texts and of the prompt against the maker's.
- `weights`: chooses the quantization (`--quant`, else the largest that fits at the context), counts the room on the disk, and downloads.
- `cut`: the judge again, on the first layers of the real weights.
- `file`: the weights in one file, then the smaller one.
- `card`: how much known texts surprise that file on the card.

Its options:

- `--quant Q`, `--context N`: the user's, kept for the next runs. `--until STEP`: stop after it. `--official-only`: they said no to the maker's
  program; each key that the official class never reads stays a doubt.
- Exit code 0: ready, or the step of `--until` is made. 3: it waits. 4: it asks the user. 1: an error (`DIARIO.md`).

**A step is made again only when something that it read has changed** (`overgear.archs.READS`): a job that waits can be run every day.

**The user's yes** to run makers' programs in the closed box is given once, to an upgrade, and stands in `CONSENT.json`; no command writes it.
Without it `run` ends with the question (exit code 4), and nothing of the program is started.

**`arch land`** puts a part of its own in the engine, once the judge has found it right. It is a command of its own because every written model runs
on that engine. A part that breaks a model that was ready is taken back; a landing that was cut is made again by the next one.

**`arch exam`** says whether what writes engines still works, after a change of the general file, of the search or of the brain: published models
whose answer is known (`overgear/archexams/<name>/`), with no weights and no network, and nothing lands. By kind:

- `wait` (`diffllama`, `dory`, `kolibri-1.1`, `matilda-quokka-1`, `olmo-hybrid`, `zaya1`): the look must say that the model waits.
- `table` (`flint`, `kolibri-1`, `minicpm5-moe`, `north-micro-vision`, `pythia`): the search must find the table.
- `part` (`apertus`, `beam`, `ergo`): the brain must write the missing block. `--no-brain` leaves these out.

Exit code 0 when all passed. `show` prints a job, or one line for each. `new`, `run` and `land` are refused in the executor's process.

## Files of a written engine

`<lab root>/archs/`:

- `a<N>/ARCH.json` (the record), `a<N>/DIARIO.md` (what failed, for whoever repairs it), `a<N>/RUN.lock`, `a<N>/work/` (what the steps found and
  left).
- `exams/<name>/EXAM.json`, `exams/<name>/work/`, `exams/RUN.lock`; `NEW.lock`.
- `CONSENT.json`: the user's standing yes: `{"answer": "always", "upgrade", "ask", "at"}`.

The maker's files and the job's own go in `<models_dir>/<repo name after the slash>/`: `<name>-<QUANT>.gguf`, and `<name>-<QUANT>.gguf.whole` until
the card has judged the smaller one.

### ARCH.json

- `id`, `repo`, `state` (`running`, `asks`, `waits`, `ready`, `failed`), `says` (Italian, for the user), `why` (English).
- `steps`: all eight: `name`, `state` (`open`, `running`, `done`, `waits`, `asks`, `failed`), `says`, `why`, `at`, `inputs` (a digest of each thing
  that it read), `seconds`.
- `way`: `table`, `part` or `wait`. `part`: `null`, or `name`, `maker` (the digest of the numbers that judged it), `landed`. `reference`: `program`,
  `class` or `null`. `library`: the release that it ran with.
- `quant`, `context`; `file`: `null` until it is made. `brought`: what is on the disk of this job: `repo`, `quant`, `files` (`path`, `bytes`,
  `mtime_ns`: `null` until whole), `bytes`.
- `asked`: keys of the configuration that no rule settled: `key`, `value`, `matters` (`false`: settled by the brain; else a doubt), `why`. `tried`:
  values that the program tried. `needed`: the bytes that the disk lacks room for, while it waits for that.

### EXAM.json of a written engine

- `name`, `kind`, `passed`, `tries`, `seconds`, `at`. `stopped`: the step where it did not go on (`look`, `maker`, `search`, `verdict`, `misfits`,
  `block`), and `why`. `brain`: who wrote the part. `before`: the last record with another brain.
- The question is `overgear/archexams/<name>/exam.json`: `kind`, `block`, `most_tries`, `most_seconds`; beside it the maker's `config.json` and
  `shapes.json` (`repo`, `sha`, `tensors`).

## Files of the table

What `overgear.archtable` leaves in the job's `work/`:

- `SOURCE.json` and copies of the repository's small files. `LOOK.json`: `way`, `says`, `why`, `part` (`block`, `tensors`, `keys`).
- `table.json`: the best table, in the form of `scripts/llama-fm-patches`. `TABLE.json`: what the search says of it.
- `KEYS.json`: for each key that nothing reads, `key`, `value`, `by` (`same numbers`, `neutral`, `list`, `agrees`, `doubt`, `brain`) and `why`.
  `search.log`, `keys.log`: what was said when no table came out.

### SOURCE.json

- `repo`, `sha`, `files` (`path`, `bytes`, `sha256`), `model_type`, `classes`, `library`, `own_program`, `account` (whose program it is).
- `tensors` (`{name: [type, shape]}`), `parameters`, `bits` (of each number as published).

### TABLE.json

- `passed`: right on both small models in one pass. It is no verdict. `tries`, `seconds`, `steps` (`[option, value]`: what was changed, in order).
- `first`, `end`: where the numbers part with the first and the last table: `model`, `layer`, `point`, `error`, `why`. `tried`: what was tried alone
  since. `notes`. `defaults`: what the maker's class adds to their configuration.

## Files of the judge

`overgear.archjudge` runs the reference and the engine on two tiny random models, `asis` (only made small) and `moved` (sizes and usual numbers moved,
so that a number written in the code shows), and compares every number.

- `~/.local/share/firemine/venv-arch/`: the makers' programs, made by `scripts/build-arch-env.sh`.
- `<lab root>/archs/engine/<family>-<12 digits>/`: what is compiled once for a build of llama.cpp.
- `<maker>/`: `MAKER.json`, `ids.txt`, `asis/` and `moved/` (each small model with its reference numbers in `ref/`); `prepare.log` alone when the
  program computes none.
- `<out>/`: `VERDICT.json`, `table.json`, `asis/`, `moved/`, and `<step>.log` when a step stopped.

### STAMP.json

Of the environment: `pins` (the sha256 of `scripts/arch-env.txt`), `releases` (`{version: {"path", "classes"}}`, the releases of transformers that are
there). Without it the environment is not finished.

### ENGINE.json of the judge

- `family`, `checkout`, `build`, `library` (the `LD_LIBRARY_PATH` of the tool), `tool`, `stamp` (the sha256 of what it was made from).

### MAKER.json

- `class`, `own_code` (it is the maker's own file), `transformers`, `agree` (whether the official class gives the same numbers; `null` when there is
  none), `order` (the modules of a layer, as they are entered).
- `models`: for `asis` and `moved`: `rounding` (the error of 32-bit arithmetic; the limit of a verdict is 100 times this), `layers`, `digest`.
- `seal`: the sha256 of the files that decide a verdict. When they are others now, the maker's side is prepared again.

### VERDICT.json

- `passed`: `true`, `false` (the engine's numbers are wrong) or `null` (nothing to judge). `step`: `conversion`, `engine` or `comparison`. `model`:
  the one that did not pass, or the nearest to its limit.
- `layer`, `point`: the first wrong layer, and the first point of the graph in it whose numbers no record of the maker has. `message`: all that is
  known, for whoever mends it. `error`, `limit`.
- `unread`: keys of `config.json` that the maker's program never reads. `ignored`: those that it reads and the converter does not. `table`, `engine`,
  `seal`: digests. `seconds`.

## Files of a file that is made and judged

`overgear.archfile` keeps them in `work/`: `TEXT.json` and `table-text.json` (the table with the words settled), `text/` (the answers of both sides,
and logs), `CUT.json`, `CARD.json`, and in `card/` what [ref_tool](ref-tool.md#ref_tool) was asked and said.

### TEXT.json

- `passed`: every token is the maker's. `vocabulary`: how the engine cuts words (`null` when nothing settles it). `texts`: tokens of each.
  `first_difference`: `text`, `at`, `maker`, `engine`. `prompt`: `same`, `differs` or `none`. `message`.

### CUT.json

- `passed`, `step`, `layer`, `point`, `message`, `error`, `limit`, as in a [verdict](#verdictjson). `layers`: how many were judged: until every kind
  is there, at most 4.

### CARD.json

- `surprise`: bits per byte of each text. `limit`: the same from a right engine (`judge/texts/EXPECTED.json`) times its `factor`. `passed`; `null`
  when a limit is missing. `guards`: the guards for 16-bit numbers were on: a file that reads badly without them is made and asked once more.

## Files of the questions to the brain

What `overgear.archbrain` leaves in `work/`:

- `brain/<n>-<name>.json`: a question and its answer: `model`, `messages`, `temperature`, `max_tokens`, `stream`, `seed`, `at`, `seconds`, `thoughts`,
  `answer`.
- `start.json`: the table that a search began from. `BLOCK.json`: `name`, `passed`, `tries`, `best` (`error`, `layer`, `point`), `seconds`.
  `fm-<name>.cpp`, `fm-<name>.json`: the part with the best body, and its table. `library/<digest>/`: the library with the part.
- `land/<job>/`, `land.log`: the verdicts of a landing. In `<lab root>/archs/`, `LANDING.json` (`name`, `patch`, `row`) while a part enters the
  family, and `land-back.log` when one was taken back.

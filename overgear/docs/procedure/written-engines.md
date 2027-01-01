# Engines that overgear writes

For a model whose architecture no engine reads. The commands and the files are in [overgear arch](../reference/written-engines.md#overgear-arch); the
general model file, its options and its parts in [scripts/llama-fm-patches](../../../scripts/llama-fm-patches/README.md). This page is the way through
them.

## The road

Most new architectures are a new combination of parts that llama.cpp has. `llama-fm` is a llama.cpp with one general graph, `fm-composed`, that keys
of the file steer: such a model needs a table and no code. A model with one step that no option describes needs a table and one C++ function, a part
of its own (`fm-<name>`). A model with a new kind of memory, or with two unknown parts, waits for the official engine.

1. `scripts/overgear arch new <owner/name>` makes the job of the repository, `a<N>`.
2. `scripts/overgear arch run <aN>` takes it through `look`, `maker`, `table`, `text`, `weights`, `cut`, `file` and `card`, and ends at the first step
   that is not done. Nothing is downloaded but the configuration, the words and the headers until the numbers are right.
3. When it says so, `scripts/overgear arch land <aN>` brings a part of its own into the engine; then `run` again.
4. `scripts/overgear arch show <aN>` says how far it is. A job that waits can be run every day: a step is made again only when something that it read
   has changed.

The maker's own program runs only in the closed box and only after the user's yes. No answer of a brain decides that a table or a part is right: the
judge alone does, by the numbers.

## Where things are

| What | Where |
|---|---|
| the record of a job, its sentences, its diary | `<lab>/archs/a<N>/ARCH.json`, `DIARIO.md` |
| the table, the maker's numbers, the last verdict, the questions to the brain and its answers | `<lab>/archs/a<N>/work/`: `table.json`, `maker/`, `verdict/`, `brain/` |
| a part of its own before it lands, and after | `work/fm-<name>.cpp`; then a patch and a row in `scripts/llama-fm-patches/` |
| the options of the general graph | `scripts/llama-fm-patches/interface.md` (for a person), `options.json` (for the programs) |
| the judge | `overgear/archjudge.py`, `overgear/judge/`; a change of a file that decides makes every maker's side again |
| the exams | `overgear/archexams/<name>/`; their results `<lab>/archs/exams/<name>/EXAM.json` |

## How to read a verdict

`work/verdict/VERDICT.json` ([its keys](../reference/written-engines.md#verdictjson)). It needs two tiny models with random weights: `asis`, and
`moved`, whose usual numbers are others, so that a number written where a key belongs is found.

- `passed` `true`: every number of both is within 100 times the maker's own rounding (the step `cut` adds the largest error of the angles that 32 bits
  may give, because its text is long: `turned` in `judge/reference.py`). `null`: nothing was judged; `step` says which program stopped, and
  `<step>.log` beside it why. `false`: the numbers are wrong.
- `layer` and `point`: the first place where they part. Begin there: what comes after is wrong because of it. `by_point` in `options.json` gives the
  options that act at that point. Layer 0 is the first; the user's sentence counts from 1.
- `model` `moved` with `asis` right: a number of the table is written as itself and has to be an expression of the configuration.
- The whole text right and the text in pieces wrong: the mistake is in what is kept between two calls (window, positions).
- `unread`: keys of the configuration that the maker's program never reads. It may not be the program that trained the model: the step `card` asks
  known texts.

A model that writes fluent text proves nothing: most wrong values do.

## How to add an option to the general file

Add one when a second model has the same step, not for one model, and give it no model's name. In one change: the patch `0001` (the graph, the key,
the converter), `interface.md`, and `options.json` (`values`, `needed_when`, `usual_configuration`, `first_point`). It has a value for "nothing" and
is required like the others, so tables and files made before it are refused: make them again. Then judge the tiny cases of the patch and of every
model that is ready, build with `scripts/build-llama-fm.sh`, and sit the exams.

## When an official engine comes

A written engine is kept until llama.cpp has its own and that one is right. Nobody has to look: the last row of a
[night](../reference/night.md#overgear-night) is `official`.

1. The converter of the newest release names the maker's class: the night makes an upgrade of the same model, with the same quantization and context,
   and starts it. It writes no engine; without a published file for the official one it waits, and is tried every day.
2. Its step `bump` moves `llama-next` when no engine reads the file yet. Then, before any campaign, the judge runs the official converter and the
   official engine on the two tiny models of the job (`work/maker/`), with no table. The verdict is in `work/official/VERDICT.json`, and `official` of
   the upgrade's [UPGRADE.json](../reference/upgrade-rules.md#files-of-an-upgrade) says for which pin.
3. Right: the campaign goes on to its adoption, and the model on the written engine leaves the launcher's list, unless it is the brain or the chat has
   it at that moment. Its file goes only when the user presses so.
4. Wrong: the upgrade ends, the written one stays, and they read «Il motore ufficiale di «<model>» dà numeri diversi dal programma di chi l'ha fatto:
   tengo il mio.» The same ending, with another sentence, when nobody could judge. It is tried again once `llama-next` is on another pin.

The part in `scripts/llama-fm-patches/` stays: take it away by hand, as below, when no model needs it.

## How to take a part away

`arch land` takes back by itself a part that breaks a model that was ready, and a landing that was cut. By hand, and in this order: the patch and its
row, then `scripts/build-llama-fm.sh --back`. The other order leaves the engine with the part in use ([the
steps](../../../scripts/llama-fm-patches/README.md#a-part-of-its-own-how-it-is-added-and-how-it-is-taken-away)). The files of a model that needs the
part do not load any more: delete the model first.

## When the brain changes

The program, the judge and the tables do not depend on the brain; the values that the search does not find, the keys in doubt and the parts do.

1. `scripts/overgear arch exam apertus beam ergo` with the new brain, when the card is free (at most half an hour for each): the table puts the result
   beside that of the brain before it. Parts that landed stay right, whoever wrote them.
2. A worse result is no reason to touch the exams or their limits: the models that need a part wait, and the others are written as before.
3. A job that waits at its table is tried again by the next `arch run`, because the brain is another.

After a change of the look, the search, the judge or the general file: `scripts/overgear arch exam --no-brain`, which needs no card. An exam whose
part has landed in the engine cannot be sat again: the brain would find the name taken, and the exam says so.

A new exam says something only of a model that nobody has corrected the program for. So write its folder first, with the kind that the maker's program
and `interface.md` give it, and let the program see it afterwards. An exam that fails is not changed until the cause is known: when the program was
wrong, the program is corrected, with a rule that names no model; when the kind was, the exam is, and the report counts it as failed at first sight.

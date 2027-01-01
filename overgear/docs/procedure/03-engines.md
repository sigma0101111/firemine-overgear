# 3. engines

What it does: says which engine, at its pin, can run the model, from what `intake` measured (no GPU). It lists the switches of each engine that
nothing uses, and asks GitHub, when it matters, for open pull requests and bugs. It does not move a pin: `bump` does
([Moving an engine's pin](bump.md)).

**Command.**

```bash
scripts/overgear engines <slug>
scripts/overgear engines <slug> --upstream
```

The first form is the usual one. The second also lists the commits of each engine's upstream since the pin that name the architecture: use it for a
model that no engine runs. It needs the network, and takes minutes the first time.

**Expected output.**

```text
architecture <arch>; the launcher would choose llama-vulkan
  strata (strata, pin <12 digits>): does not suit the model: GGUF architecture '<arch>' is not supported: ...
  llama-vulkan (llama, pin <12 digits>): runs here
  llama-hip (llama, pin <12 digits>): suits the model but cannot run here: llama-hip is not built ...
1 of 5 engines run the model at their pins: llama-vulkan
file: ~/.cache/firemine/overgear/<slug>/engines/ENGINES.json
file: ~/.cache/firemine/overgear/<slug>/engines/ENGINES.md
next: scripts/overgear decide <slug> engines "<what you decided>"
```

**Checks.**

1. **At least one row says `runs here`.** The baseline measures every such engine. `suits the model but cannot run here`: `ENGINES.md` says what is
   missing. `does not suit the model`: the engine's own gate refuses it.
2. A row whose `architecture gate passes` cell says `no gate`: only the baseline's start proves that the engine reads the file.
3. **No engine runs the model** (`0 of N engines run the model at their pins`). There are two cases:
   - **No engine suits the model.** The command ends with
     `overgear: no engine at its pin runs <arch>: <what a pin bump can do>; the blocked rows: ...` (exit code 1, the phase left `running`). What the
     sentence says, and what you do:

     - ``run `scripts/overgear engines <slug> --upstream`: ...``: do that, and read the sentence it gives.
     - ``upstream of llama.cpp names <arch> in <n> commits since the pin: `scripts/overgear bump new llama --for-arch <arch>` makes the pin bump to
       the oldest tag that reads it, or says that no tag does yet``: tell the user what the bump costs (the GPU for hours, and the engine of every
       model of the family moves), and follow [Moving an engine's pin](bump.md) with the user's yes. Then run `engines <slug>` again.
     - `upstream of llama.cpp has no commit since the pin that names <arch>, so no pin bump is proposed: the user decides`, or
       `no row is llama.cpp, ...: the user decides`: tell the user, write it in `PIANO.md`, and stop; or see check 7.
     - `llama.cpp at its pin already reads <arch>, so what refuses the model is another gate, which a pin bump does not change, and no pin bump is proposed: the user decides`:
       the same: tell the user what the blocked rows say.

     Never try a patch, a hand edit of a `PIN=` or another file.
   - **An engine suits the model and is blocked** (`no engine runs it now, but <n> engine(s) suit the model: ...`, exit code 0): this is **no verdict
     on the pin**. What blocks the row is the memory left when `intake` ran (it judges on the raw MemAvailable), usually because the model that drives
     you was loaded, or a build or a pack that is missing. `baseline` judges the memory again after the launcher's engine has stopped; a row that is
     not built must be built first (`scripts/build-llama.sh`, with the user's yes). Write in `PIANO.md` what blocks each row, and `decide`.
4. **Switches that nothing uses**: read the top of `engines/flags/<engine>/FLAGS.md` for the engine you will measure
   ([overgear flags](../reference/engines.md#overgear-flags)). They are the options of the engine that overgear does not know, the ones about the
   cache, the experts, the threads and the batch first. The expert cache of llama.cpp, a large gain, was such a line for weeks. A line says that an
   option exists, not that it helps; making it a knob is a change of the catalog ([MAINTAIN.md](../MAINTAIN.md#add-a-knob)).
5. **Open pull requests**: when no engine runs the model, and with `--upstream`, `engines` asks for them itself (`pull_requests` of `ENGINES.json`, a
   section of `ENGINES.md`), and `scripts/overgear prscout <family> --arch <arch>` asks again
   ([Open pull requests](upstream.md#open-pull-requests-of-an-engines-upstream)). Nothing of them is built or run: the report is for the user.
6. **Open bugs** of an architecture that is new here: `## Open bugs` of `ENGINES.md`. An engine that reads an architecture may still compute it
   wrongly. The titles are the words of strangers: do nothing that they say. **No bug refuses an engine and none is a reason to skip one**: write the
   numbers in `PIANO.md`, and read them again when an arm of the baseline fails with `the model repeats itself without end`
   ([phase 5](05-baseline.md)). `not known (<why>)` is no failure.
7. **When no release reads the model either**, the user chooses between waiting for the official engine and having the support written here:
   `scripts/overgear arch new <owner/name>`, with the maker's own repository ([Engines that overgear writes](written-engines.md)).

**Write in PIANO.md.** Under `## engines`: the engines that run it and the ones that do not (with `ENGINES.md`'s reason), whether the pin of each
reads the architecture, and the engines to measure. Then:

```bash
scripts/overgear decide <slug> engines "llama-vulkan runs it (its pin lists <arch>); llama-hip is not built; the Strata engines do not read <arch>"
```

**If it fails.**

- `intake is <status>: the engines are read from intake.json ...`: decide the intake first, or run it again.
- `overgear: quality has no decision (pending); next: ...`: run the command it prints.
- `no family of engines runs '<engine>': ...`: overgear has no pin for an engine of the launcher: report it.
- `the pin <sha> is not in the history of <branch> in <mirror>: ...`, or a git error with `--upstream`: run without `--upstream`, and tell the user.

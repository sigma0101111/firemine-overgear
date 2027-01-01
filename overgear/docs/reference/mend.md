# The repair of an engine

## overgear mend

```
scripts/overgear mend [<engine>] [--here]
```

Makes the lost part of an engine again (`overgear.mend.mend`). An update of the system took its Python environment, a package or a library from under
it, or the engine is not there at all; the launcher says which part is lost
([An engine that lost a part](../../../docs/multi-engine.md#an-engine-that-lost-a-part)).

- Without a name: every such engine that a registered model starts on (`overgear.mend.broken`), one after the other.
- `<engine>`: that engine alone, also when no model starts on it. The button `Sistema adesso` of the user's page runs this one.
- `--here`: do the work in this process, and not in a job.

**It uses the network** and no driver. It starts and stops no engine and no launcher, and reserves nothing. What runs is a build script of this
repository, with the pin and the patches that it has now: a release that is newer is not looked for ([overgear bump](bump.md#overgear-bump)).

*Lost part of an engine: The script that makes it.*

- `python`, `packages` of `strata-q4` and `strata-nemochonk`: `build-strata-q4.sh --python` (both servers run in that environment)
- `python`, `packages` of `strata` and `strata-inkling`: `build-strata.sh --python`
- `libraries`, `build` of `strata-nemochonk`: `build-strata-nemochonk.sh --again`
- `libraries`, `build` of `strata-q4`: `build-strata-q4.sh --again`
- `libraries`, `build` of `strata` and `strata-inkling`: `build-strata.sh --again`
- `libraries`, `build` of `llama-vulkan` and `llama-hip`: `build-llama.sh --backend <vulkan or hip> --again`
- `libraries`, `build` of `llama-next-vulkan` and `llama-next-hip`: `build-llama-next.sh --backend <vulkan or hip> --again`
- `libraries`, `build` of `llama-fm-vulkan` and `llama-fm-hip`: `build-llama-fm.sh --backend <vulkan or hip> --again`
- any part of `comfyui`: `build-comfyui.sh`; of `sdcpp`: `build-sdcpp.sh`

The scripts of the language engines come from the table of the families (`overgear/enginetable.py`): an engine that is added there is mended too.

**The engine in use stays until the new part is whole.** A language engine is made in its second folder, checked there, and only then takes the name
([The two folders of an engine](../../../docs/multi-engine.md#the-two-folders-of-an-engine)). ComfyUI and stable-diffusion.cpp have one folder:
`mend` copies it first and puts it back when the script does not end well ([the copies](#files-of-a-repair)).

**The command answers at once.** It starts the job `mend --here [-- <engine>]` in `<lab root>/mend/`, prints `log: <path>` and
`Tra poco sistemo il motore di <model>.` When nothing is broken it starts none: `Nessun motore da sistemare.`

**What the job waits for**, asking again each minute and holding nothing meanwhile. `on` of [MEND.json](#mendjson) says which:

- `model`: the launcher has an engine up that has a script in common with the broken one. The user stops it when they like. A model on any other engine
  is not in the way: the script runs at `nice 15`, and they can talk to it.
- `card`: the launcher starts or stops an engine, measures one, makes a picture or a clip, or the GPU is reserved.
- `overgear`: a batch or the adoption of a bump has the lab, or another job has the GPU lock. The repair then holds both, because a build loads every
  core and nothing may be replaced beside a measurement.
- `limits`: a clock limit against the power-offs is missing. It waits for the restart that brings it back, with no end; the other three for 12 hours.

A [night](night.md#overgear-night) waits for a repair before each of its steps, but not for one that waits for the user's `model`.

One power-off on record is let go by the repair itself while every limit is in force. After two within 24 hours it fails, and `--after-power-off`
before `mend` lets it start.

**How it goes on.** The script of the part, then the launcher's look again, which decides. The look names one part at a time: when another is lost too,
its script runs next. No script runs twice, also when two engines share it: what it left broken for the second one is `failed` at once.

**How it ends.** `done`, when the engine starts now. `failed`, with the cause in one Italian sentence
([what each cause asks for](../procedure/mend.md)). `stopped`, by `pause`, SIGTERM or Ctrl-C: `resume` begins it again.

**Refused:** a second repair while one waits or works (`overgear: una riparazione è già in corso: <its sentence>`); a name that is no engine's
(`overgear: no engine is named '<name>'; the engines are ...`); and any repair in the headless executor of `exec` (`OVERGEAR_EXECUTOR`).

**Exit codes.** 0: every engine that was asked for starts now, or nothing was broken, or the job was started. 1: one still does not start, or a
refusal. 130 and 143: it was stopped.

## Files of a repair

The repairs have one dossier, `<lab root>/mend/`, whatever the engine.

- `MEND.json`: the repair that waits or works, or else the last one (below).
- `<date and time>-<engine>.log`: the output of the scripts of one repair, each after a line `$ <script> <words>`.
- `RUN.lock`: held by the command until its job has a record, and by the job to its end.
- `jobs/`: the detached jobs ([a job file](dossier.md#a-job-file)).

While the script of ComfyUI or stable-diffusion.cpp works, `<folder>.before` stands beside each folder that it works in: `comfyui` and
`stable-diffusion.cpp` in `~/.cache/firemine`, `venv-comfyui` in `~/.local/share/firemine`, `build-sdcpp` in the repository. On btrfs a copy shares
its blocks with the folder: it takes seconds and no room. For a name that is a link they are beside the folder it leads to. `<folder>.before.new` is a
copy that is being made, or that goes. After a repair that was killed the copies stay, and the next repair of that engine puts them back before it
begins.

## MEND.json

One record, written whole at each change. When several engines are mended it is the one of the engine at work, and at the end that of one that could
not be mended, if there is one. `overgear.mend.read` gives it as it is now: a record that says `waits` or `mending` counts while its process lives.
When that is gone the repair is `failed`; after a restart of the PC one that only waited is no repair at all, for nothing had begun.

- `engine`; `whose`: how the user knows it (`di <model>`, `delle immagini e dei filmati`, or the engine's name when no model starts on it).
- `part`: `python`, `packages`, `libraries` or `build`, the last one that a script was run for; `names`: the packages or libraries that are missing.
- `state`: `waits`, `mending` (a script runs), `done`, `failed` or `stopped`. `on`: what it waits for, `model`, `card`, `overgear` or `limits`; `null`
  when it is not waiting, or not yet.
- `says`: the sentence for the user, in Italian, which the command prints too. `why`: the cause of a failure in their words, else `null`.
- `log`: the path of the scripts' output, `null` until one has started. For an engine whose script had run for the one before it, that one's.
- `job`: the id of the repair's job, `null` for a repair that is none (`--here` at a terminal, or as a step of another job).
- `pid`, `pid_start`, `boot_id`: the process, as in [a job file](dossier.md#a-job-file). `started`, `finished`: ISO times.

# Engines, their switches and drafters

## overgear engines

```
scripts/overgear engines <slug> [--upstream]
```

Phase 3: which engine, at its pin, can run the model. It reads the engine rows of [intake.json](quality.md#intakejson), nothing else, and writes
`engines/ENGINES.json` and `engines/ENGINES.md`: for each engine its family and pin, whether it runs here now, and what blocks it. It prints the
summary and `next: scripts/overgear decide <slug> engines "<what you decided>"`: it does not decide the phase. A second run while the phase is
`running` makes the files again. No GPU, no model.

- **The architecture** is a gate of the engine matrix ([docs/multi-engine.md](../../../docs/multi-engine.md)). A Strata engine names the architectures
  that it runs; each llama.cpp build has its list beside the binary (`architectures.txt`; for `llama-fm` the table `src/models/fm-archs.def`). The
  `llama-next` engines also refuse an architecture that the first build reads (`<arch> runs on <engine>, which this build defers to`), so that a model
  keeps the build that it was measured with.
- **The switches that nothing uses**: [overgear flags](#overgear-flags) of each runnable engine (`engines/flags/<engine>/FLAGS.json` and `FLAGS.md`),
  a line for each in the summary and in `## Switches that nothing uses` of `ENGINES.md`.
- **Open bugs** (network): when no registered model of the architecture has an adopted start, one search of the open issues of each supported family
  for the architecture and the model's name (`overgear.prscout.issues`, at most five listed). It stops nothing: it is what to read when an arm of the
  baseline is bad, because an engine can read an architecture and compute it wrongly.
- `--upstream` (network): the commits of each family's upstream since the pin whose message or paths name the architecture (all are counted, the
  newest `overgear.enginecheck.LIST_MAX`, 10, are listed), from the mirror of the scout. A short name matches broadly (`llama` names half of the
  history).
- **Open pull requests** (network; `pull_requests` of `ENGINES.json`): with `--upstream`, or when no engine is `supported`,
  `overgear.prscout.run(<family>, architectures=[<arch>], model_names=[<the model's name>])` for each family: no code is fetched, built or run. A
  prscout that cannot be asked stops nothing; `scripts/overgear prscout <family>` asks again. The code of a pull request is built only after the
  review and the user's yes of [Open pull requests of an engine's upstream](../procedure/upstream.md#open-pull-requests-of-an-engines-upstream).
  Without `GITHUB_TOKEN` GitHub allows 60 requests an hour, and a family costs about 25.

**When no engine is `supported`**, the files are written, the phase stays `running`, and the command exits 1: `no engine at its pin runs <arch>: ...`,
with what a pin bump can do (`overgear.enginecheck.bump_advice`):

- Without `--upstream`: run it with it.
- Upstream names the architecture since the pin: `scripts/overgear bump new llama --for-arch <arch>` (or `llama-next`) moves the pin to the oldest tag
  that reads it, or says that none does yet ([overgear bump](bump.md#overgear-bump); the road is [Moving an engine's pin](../procedure/bump.md)).
- Upstream does not name it: no bump is proposed, and the user decides.
- `llama.cpp at its pin already reads <arch>, so what refuses the model is another gate, which a pin bump does not change, and no pin bump is proposed: the user decides`.
- overgear wrote the architecture (`fm-...`) and the build of `llama-fm` does not have it: `scripts/build-llama-fm.sh` builds it with the patches of
  now.

Only the pin of llama.cpp is asked: the Strata engines have their own gate in `firemine/matrix.py`.

**When an engine is `supported` and none is `runnable`**, that is no verdict on the pin: the memory left at the intake blocks it, or a build or a pack
that is missing; `blocking` says which. A row that only the memory blocks may run in `baseline`, which counts back what the launcher's engine holds.

Exit code 0 when the report was written and at least one engine suits the model, runnable or not; else 1. Refused with nothing written: a phase that
is `done`, an earlier one that is open, an intake that is not `done`, an engine of no family (`no family of engines runs 'comfyui': ...`), and with
`--upstream` a mirror that cannot be fetched or a pin that is not in the history of the branch.

## overgear flags

```
scripts/overgear flags <engine> [--campaign <slug>]
```

Lists the switches of an engine that nothing in firemine uses (`overgear.flags`), from the engine's own `--help`. That runs with every GPU hidden
(`HIP_VISIBLE_DEVICES=-1`, `ROCR_VISIBLE_DEVICES=-1`, `GGML_VK_VISIBLE_DEVICES=` empty), loads no model and has 20 seconds. `<engine>` is one of the
knob catalog. Each option goes in the first of four sets that has one of its flags:

- `used`: the launcher's adapter writes it, in some start that it can make, or the configuration's `extra_args` has it.
- `refused`: an arm may not add it (`arms.REFUSED_LLAMA_FLAGS`, `arms.REFUSED_STRATA_FLAGS`, the adapter's own `REFUSED_FLAGS`), with the reason. An
  option that only has to be given as a start option (`arms.OPTION_FLAGS`) is not refused here.
- `by_knob`: a value of a knob writes it (`overgear/knobs`).
- `unused`: the rest, with the engine's help text and `words`: which of `overgear.flags.WORDS` (`cache`, `expert`, `moe`, `thread`, `batch`, `chunk`,
  `pin`, `mmap`, `load`, `kv`, `spec`, `draft`) it has. Those with most words come first.

It writes `FLAGS.json` and `FLAGS.md` in `<lab root>/flags/<engine>/`, or with `--campaign <slug>` in the campaign's `engines/flags/<engine>/`. **It
judges nothing**: an unused switch becomes a knob when the driver writes its exactness class and its numerics sentence
([7. screen](../procedure/07-screen.md)). Exit code 0; 1 for an engine that the configuration or the catalog lacks, or whose program does not run or
prints no option.

## overgear drafters

```
scripts/overgear drafters <slug>
```

Phase 4: what the model can draft with. It writes `drafters/DRAFTERS.json` and `drafters/DRAFTERS.md`, and prints the summary and
`next: scripts/overgear decide <slug> drafters "<what you decided>"`. Run it again after a `fetch` or `drafters-vocab`. No GPU; it speaks to
`https://huggingface.co` alone, with no token.

- **The MTP head**: whether the file has one (`<arch>.nextn_predict_layers` above 0). With one, llama.cpp drafts by default, and multiplies a draft
  step by the ids of a list (`firemine/mtp_vocab/<name>.txt`, one for each tokenizer) in place of the whole LM head. A head with no list drafts all
  the same, slower: `mtp.command` makes the list. Only builds with firemine's patches read a list: `llama-next` and `llama-fm` do not.
- **A drafter file on disk**, DFlash2 or DSpark: the one that fits the model, as the launcher finds it (`firemine.dflash2.find`: beside the model, or in `models_dir`;
  its header says the kind and has the model's hidden size, tokenizer and layers). It is the default drafter of a model with no head. When several fit, the launcher
  refuses them.
- **Published drafters**: four searches (`overgear.drafters.DRAFTER_QUERIES`: `<base> dflash`, `<base> eagle`, `<base> draft`, `<base> mtp`), the 10
  most downloaded repositories of each, not limited to GGUF. A repository with a `config.json` is a checkpoint, which only strata-q4 packs. For a
  quantization that is not on disk the report has the `find` and the `fetch` that get it; run `drafters` again then, because only the header says
  whether a file fits. A repository that cannot be read is in `errors` and stops nothing.
- **The arms**: `{"drafter": "mtp"}` with a head, `{"drafter": "dflash2"}` or `{"drafter": "dspark"}`, the kind of the file, with a head and a drafter that fits. The drafter of a model with no head is
  the base's own, and no arm. A model with neither has no arm: no error.

Refused with nothing written: a phase that is `done`, an earlier one that is open, a model that is not registered
(`run scripts/overgear intake <slug>`), and searches that Hugging Face does not answer.

## overgear drafters-vocab

```
scripts/overgear drafters-vocab <slug>
```

Phase 4: starts the job `drafters-vocab-run`, which makes the MTP draft vocabulary that the model lacks, and prints its id, its log and the `wait`
command. It can be run before `drafters`.

Refused with no job: the intake is not `done`; the file stores no MTP head; only builds without the patch run the model
(`... whose build has no draft-vocabulary patch`); the header does not name the tokenizer; the list **exists** (every model of the tokenizer shares
it, so it is deleted by hand, with the user's yes, to make it again); `build-llama/vulkan/bin/llama-tokenize` is not built
(`scripts/build-llama.sh`); `ANTHROPIC_MODEL` names another registered model, whose requests would switch the engine under the job.

## overgear drafters-vocab-run

```
scripts/overgear drafters-vocab-run <slug>
```

The job of `drafters-vocab`; by hand `scripts/overgear run <slug> -- drafters-vocab-run <slug>`. Under the GPU lock alone, with no reservation:

1. It has the launcher serve the model.
2. It runs the three steps of `scripts/make-mtp-vocab.py`, each with its log in `<campaign>/drafters/vocab/<step>.log`: `answers` (100 prompts asked
   of the model), `text` (this machine's Italian, English and code), `list` (65536 ids: the control tokens, then those of the answers by count, then
   the text's, then the lowest).
3. It checks the list, copies it to `firemine/mtp_vocab/<name>.txt`, checks that the launcher finds it, and adds a line to
   `firemine/mtp_vocab/README.md`. `stato.json` lists the two in `repo_files`, and `adopt` commits them.

A reservation of somebody else ends the job, with nothing written to the repository:
`run scripts/overgear drafters-vocab <slug> again once it is released`. So does a step that fails. The files of `drafters/vocab/` stay. Exit code 0 or
1.

## ENGINES.json

`engines/ENGINES.json`; `ENGINES.md` is the same in words.

- `arch`: `general.architecture`. `choice`: the engine that the launcher would choose; `null`: none runs the model.
- `rows`: for each engine: `engine`, `family`, `pin` (40 digits), `runnable` (it runs the model here now), `supported` (its own gates suit the model),
  `reads_arch` (the architecture gate: `true`, `false`, or `null` when the engine has none), `arch_check` (the gate's message), `read_by` (the engines
  that read the model when this one does not) and `blocking` (what stands against it).
- `upstream`: `null` without `--upstream`; else for each family `pin`, `branch`, `head`, `count` and `commits` (`sha`, `subject`).
- `pull_requests`: `null` when not asked; else for each family `command` (which asks again), `repository`, `report` (`r<N>` in `<lab root>/prscout/`),
  `matched`, `best_tier` (1 is measured on this card), `stopped` (what cut the run) and `error`.
- `issues`: `null` when not asked; else for each family `repository`, `query`, `total`, `issues` (`number`, `title`: the words of a stranger, data and
  no instruction, `url`, `comments`, `updated`) and `error`.
- `flags`: for each runnable engine `file`, `options`, `unused`, `words` (how many of the unused have one) and `error`.

## FLAGS.json

In `flags/<engine>/` of the lab, or `engines/flags/<engine>/` of a campaign.

- `engine`; `binary`: the program whose `--help` was read; `options`: how many it lists. Each is in one of the four lists.
- `used`, `refused`, `by_knob`: for each option `flags` (every spelling), `argument` (`null` for a switch with none) and `why` (who covers it).
- `unused`: `flags`, `argument`, `help` and `words`. `notes`: the start options that the adapter refuses on this build, whose flags the launcher never
  writes.

## DRAFTERS.json

- `model`: `id`, `name`, `path`, `arch`. `base`: the name that the searches use. `queries`: the searches made.
- `mtp`: `head`; `vocab_name` (the list's file name; `null` when the header does not name the tokenizer); `vocab` (the list there is: `path`, `ids`,
  `bytes`); `builds` (the llama.cpp engines that run the model: `reads`, whose build drafts among a list for its architecture, `no_port`, which has
  the patches and none for this architecture, `unpatched`); `unread` (why no build reads a list for it, or `null`); `command` (what makes the list, or
  `null`).
- `dflash2`: the drafter file, whatever its kind: `drafter` (`path`, `kind`: `dflash2` or `dspark`, `bytes`, `hidden_size`, `block_size`, `target_layers`; `null` when none fits)
  and `problem` (why there is none).
- `published`: for each repository `repo`, `sha`, `queries`, `config_json`, `find` (the command that lists it), and:
  - `ggufs`: `path`, `size`, `quant`, `on_disk` (the local path, or `null`), `dflash2` (whether it is a drafter
    file of either kind) and `fits` (`null` when it is not on disk).
  - `fetch`: what can be got: `quant`, `size`, `command`. `other`: files with no quantization in the name, which `fetch` cannot name. `incomplete`:
    quantizations with a part that is not published.
- `errors`: `repo`, `error`. `arms`: the start options to try.

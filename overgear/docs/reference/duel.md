# Duels: a file scored against another

## overgear duel

```
scripts/overgear duel <name> --reference <gguf> --candidate <label>=<gguf> [--candidate <label>=<gguf> ...] [--engine llama-vulkan|llama-hip|llama-next-vulkan|llama-next-hip|llama-fm-vulkan|llama-fm-hip] [--rule kl.bootstrap=500]
```

The novelty check of a published quant: how far is each candidate file from a reference file? The reference writes a continuation of the 24 frozen
prompts, each candidate scores the same text, and KL20 is the distance ([Novelty checks](../procedure/novelty.md) has the steps). It is a study, not a
phase: its directory is `<campaign root>/duels/<name>/`. It checks and hashes the files, says whether the reference thinks (then it writes up to 1024
tokens of thought for each prompt, on the CPU: hours), and starts the job `duel-run`.

- `<name>`: lowercase letters and digits separated by single `-`.
- `--reference <gguf>`: the highest-precision file at hand. `--candidate <label>=<gguf>`, repeatable: the order given is the order of the report. A
  split file is named by its first part.
- `--engine` (default `llama-vulkan`): whose `llama-server` and `ref_tool` are used, on the CPU. One that does not read the architecture is refused
  before the hash, with the one that does.
- `--rule key=value`: another rule than the default (`kl.topk`, `kl.continuation_tokens`, `kl.bootstrap`, `kl.seed`, `kl.flip_margin_nats`,
  `guard.*`); `DUEL.md` names it.

A candidate with more bits per weight than 1.02 times the reference's gets a `warning:`: the reference is then no yardstick for it.

Refused, exit code 1, with nothing written:

- `the model that drives you (<id>) is one of the model files of this command: the GPU hold would stop it. Run the command from another model or from Claude`
- a file that is missing or is no GGUF; `<label>: <path> is part <k> of <N>: name the first part, <path>`; a header with no tokenizer.
- `<label>: architecture <a> differs from the reference's <b>`, `<label>: block count <n> differs from the reference's <m>`,
  `<label>: tokenizer differs from the reference: teacher forcing needs one tokenizer`: it is not the reference's model.
- a `ref_tool` or a server that is missing or old: the message has the command that builds it.
- `<path>/PLAN.json exists: a duel is planned once; ...`: `scripts/overgear duel-run <name>` goes on with it.

## overgear duel-run

```
scripts/overgear duel-run <name>
```

The job of `duel`; run it again after an error or a kill (it takes an hour or more). Each file is written whole and skipped when it exists:

1. `ids.jsonl` and `THINKING.json`, `ref-gen.tsv`, `ref.tsv`: the reference's ids, continuations and distributions, made as
   [numerics-run](numerics.md#overgear-numerics-run) makes them (`overgear.numerics.reference_steps`).
2. `cand-<label>.tsv`: each candidate on the reference's text.
3. `DUEL.json`, `DUEL.md`: made again at every run.

- **What another duel of the same reference has made is taken**, also the rows of a candidate that it scored: the same files by their hash, the same
  engine, prompts and continuation. The log and `DUEL.md` say
  `the reference's files, and the rows of each candidate that it had scored, are those of duel <name>: the same model, prompts and tool`. A duel and a
  `numerics` take nothing from each other: their ids are not made alike.
- `duel: no step uses the GPU: ...`: every card is hidden (`GGML_VK_VISIBLE_DEVICES`, `HIP_VISIBLE_DEVICES`, `ROCR_VISIBLE_DEVICES`), but the run
  takes the GPU hold once, for the RAM: the launcher's model is stopped, and loads again after.
- **A model larger than the RAM is read, not refused**: `ref_tool` never turns mmap off, so its pages come from the disk again and again, which is
  slower, not unsafe. The log says it before the first step:

```text
duel: the largest model to run is <path> (<x> GiB in <files>); MemAvailable is <y> GiB, MemTotal <z> GiB, with the launcher's model stopped; read through mmap: the pages beyond the RAM are read again from the disk, which is slower, not unsafe; the memory guard watches MemAvailable and the swap-ins
```

- The memory guard stops a step that starves the machine (`<file>: stopped by the memory guard: <reason>`), and the next run makes it again. A file
  that changed since the plan is refused. A reservation that the launcher dropped ends the run with `launcher answered 409 reservation_lost`; run it
  again.

Exit code 0 when it finished and `DUEL.md` is written, 1 on an error.

## overgear duel-wait

```
scripts/overgear duel-wait <name> <job> [--max-minutes N]
```

`wait` for the job of a duel, which has no campaign: prints its log, then `job <job> <state>: exit code N`, and returns that code; 124 after
`--max-minutes` (30) while the job still runs (`wait again: scripts/overgear duel-wait <name> <job>`).

## Files of a duel

In `<campaign root>/duels/<name>/`. A step whose file exists is skipped, and `PLAN.json` is written once.

- `PLAN.json`, `DIARIO.md`, `jobs/<job>.json`, `jobs/<job>.log`.
- `ids.jsonl`, `THINKING.json`, `gen-in.tsv`, `ref-gen.tsv`, `score-in.tsv`, `ref.tsv`, each output with its `.log`: in the format of
  [ref_tool](ref-tool.md#ref_tool). A file that was taken from another duel has no `.log` here.
- `cand-<label>.tsv`, with its `.log`: the rows of a candidate. Rows that were taken from another duel have no `.log` here, and `duel-run` tells its
  own by it: do not delete it alone.
- `REFERENCE-FROM.json`: which duel that was ([REFERENCE-FROM.json](numerics.md#reference-fromjson)). `MEMORY.json`, `DUEL.json`, `DUEL.md`.
- `NOVELTY.md`: written by the driver: the claim, what was measured, the verdict, in plain sentences for the user.

### duel PLAN.json

- `engine`. `reference`: `path` (the first part), `size` (of all parts), `bits_per_weight` (from the headers; `null` with no tensor), `parts` (each
  `path`, `size`, `mtime_ns`, `sha256`). `candidates`: each `label`, and the same.
- `prompts`: `file`, `sha256`. `rules`: whole ([RULES.json](dossier.md#rulesjson-and-ruleslock)); a duel uses `kl.topk`, `kl.continuation_tokens`,
  `kl.bootstrap`, `kl.seed` and `guard`.

### DUEL.json

- `reference`: `path`, `size`, `parts` (each `path`, `size`, `mtime_ns`, `sha256`). `reference_from`: the duel whose steps were taken, or `null`.
- `largest_set_bytes`, `mem_available_bytes`, `mem_total_bytes`: as in MEMORY.json; `null` when no step was made.
- `thinking`: what the chat template says and what was scored: `mode` (`off`, `forced`: it thinks whatever is asked, `none`), `source`, `text`,
  `open`, `close`, `efforts`, `thought_tokens_max`, `answer_tokens`, `thought_prompts`, `positions` (`thought`, `answer`), and the prompts whose
  thought never closed (`unfinished`), was closed by `ref_tool` (`closed_here`), or that have no answer (`unanswered`).
- `candidates`: for each label:
  - `size`, `parts`, `mean_interval` (95 %, over prompts).
  - `all`: `n`, `mean`, `median`, `p95`, `max` (of KL20), `top1` (percent), `flips` (confident flips), `target_lp_change` (of the reference's own
    token), `outside_mass`, `ref_outside_mass` (what KL20 does not see), `first` (the first token: reported, never judged).
  - `groups`: the same for `quick`, `italiano`, `code`, `math`, `u2`, `u5`; for a model that thinks each is two, `<group> (thought)` and
    `<group> (answer)`. `answer`: the answers alone, or `null`.
- `pairs`: `<a> vs <b>`: `mean`, `low`, `high` of the difference. Negative is `a` closer to the reference; **a difference whose interval contains 0 is
  not measured**.

### MEMORY.json

What the last run that made a step saw, with the launcher's model stopped: `largest_set_bytes` (the largest model that was left to run),
`mem_available_bytes`, `mem_total_bytes`.

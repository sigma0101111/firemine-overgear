# 1. intake

What it does: reads the model's header, registers the model with the launcher, asks what each engine can do with it at the campaign's context, writes
`intake.json`, and hashes every file of the model once (as long as reading it from the disk takes). No GPU.

**Command.**

```bash
scripts/overgear intake <slug>
```

**Expected output.**

```text
hashing gemma-4-E4B-it-Q8_0.gguf (8.2 GB)
model gemma-4-e4b-it-q8-0-c17069: <path of the file> (gemma4, Q8_0, 1 file)
sizes: weights 7.6 GiB, VRAM 24.0 GiB, RAM 59.9 GiB (55.4 GiB available): fit the VRAM
engines at context 131072 (the launcher would choose llama-vulkan):
  strata: not eligible: GGUF architecture 'gemma4' is not supported: ...
  llama-vulkan: usable, config {"max_context": 131072}
    [warn] host_weights: 2.8 GiB of weights are read from host RAM: decode speed depends on the CPU and its memory
file: ~/.cache/firemine/overgear/gemma-4-e4b-it-q8-0/intake.json
next: scripts/overgear decide gemma-4-e4b-it-q8-0 intake "<what you decided>"
```

**Checks.**

1. The `model` line names the file you meant and its quantization is the one asked for. `WARNING quantization: ...` means that it is not: every arm
   would be refused. Stop and tell the user.
2. `sizes` says whether the weights fit the VRAM. A model that does not fit needs an engine that offloads (an expert cache, a share for the CPU).
3. One line for each engine:
   - `usable`: it can run the model here, now, at this context.
   - `eligible, cannot run here: <why>`: something is missing: a build, a pack, or memory. Ask the user, or build it as
     [multi-engine.md](../../../docs/multi-engine.md) says and run `intake` again before you decide. Otherwise note it and go on with the usable ones.
   - `not eligible: <why>`: the engine does not read this architecture. Normal for most.
   - `[served as another type] <n> BF16 tensors ... are served as Q8_0` (strata-q4): the engine does not run those tensors as the file has them, and
     nothing measures the difference. Write the count in `PIANO.md`; whether it is acceptable is the user's decision.
4. `the launcher would choose X` is a hint from before any measurement, not the winner.
5. `host_weights` means that part of the weights is read from RAM, so the CPU counts too. `display_on_gpu` means that a monitor hangs on the card that
   runs the models: it costs memory and speed. With a processor that has its own graphics, the monitor belongs on the motherboard's output.
6. `WARNING the card is not free (N GB of VRAM in use)` is normal while the model that drives you is loaded. The rows are then pessimistic; `baseline`
   plans with that memory given back.
7. From now on the model's files must not be written again, moved or replaced: every arm compares them with what was hashed.

**Write in PIANO.md.** Under `## intake`: the engines to pursue, the ones left out and why, the warnings that matter, and the context. Then:

```bash
scripts/overgear decide <slug> intake "pursue llama-vulkan and llama-hip (both usable at 131072); Strata engines not eligible (gemma4); host_weights 2.8 GiB on both"
```

**If it fails.**

- `overgear: no campaign '<slug>' in <root>`: use a name of `ls ~/.cache/firemine/overgear/`, or make the campaign with `new`.
- `overgear: <earlier phase> has no decision (...); next: <command>`: run the command that it prints.
- `overgear: intake is done`: go on with `scripts/overgear next <slug>`. When `intake.json` is a report of an older overgear (it has no row for an
  engine that came later), `scripts/overgear reopen <slug> intake "<why>"`, then `intake` and `decide` again.
- `overgear: the intake was reopened and the model's files are not the ones that campaign <slug> recorded ...`: put the file back as it was, or start
  another campaign for the new one.
- `overgear: <reason of the classifier>`: the launcher cannot read the file: look with `scripts/firemine classify <path>`.
- `overgear: the registry holds <path> as <id> but cannot read it: ...`: the file changed since it was registered. Tell the user; with a yes,
  `scripts/firemine remove <id>` unregisters it (the file stays).
- `overgear: cannot hash <path>: <reason>`, `overgear: <path> changed while it was hashed ...`: a download or a copy is still writing it. Wait, then
  run `intake` again.

# Patches to upstream llama.cpp b13448 for `llama-next`

firemine runs a second llama.cpp, upstream's tag b13448 (commit `3ea58b123c87a5a9f414fd9cd7476092655e6b8f`, 2026-12-18), for the engines
`llama-next-vulkan` and `llama-next-hip`. It exists for Mistral 5 Nano (GGUF architecture `nemochonk`), which the launcher's own build
(`scripts/build-llama.sh`, b12977 with the patches of `scripts/llama-patches`) cannot read. This build is
upstream's source as tagged with the patches of this directory (the table at the end; an empty table: as tagged).

- A patch is a file named `NNNN-what-it-does.patch` (four digits, then a short lowercase subject), made with `git format-patch` from a
  clone of llama.cpp at the pin where each change is one commit.
- `scripts/build-llama-next.sh` applies the patches with `git apply`, in name order, to a clean checkout of the pin beside the one in use, and
  leads `~/.cache/firemine/llama.cpp-next` there when the build is done (docs/multi-engine.md, "The two folders of an engine"). A patch that does
  not apply stops the build; a changed or removed patch takes effect at the next run. Nothing else is kept in that checkout. Without any the
  build is upstream's source.
- Paths in a patch are those of the llama.cpp repository (`src/...`, `ggml/src/...`, `common/...`).
- When the pin moves, every patch is checked against the new commit and dropped when upstream has the change.
- A patch that changes a kernel or a numerical path is checked against an independent reference, and one that claims a speed carries the
  measurement (AGENTS.md); the numbers go to `docs/amd-rdna3.md`.
- The options of the old build that act only through its patches (`draft_vocab`, `expert_readahead`) do nothing here and the launcher
  refuses them for these engines; a patch that gives them back is a change of that rule, made in the same commit.
- Table of the patches:

| Patch | What | Checked |
|---|---|---|

# Patches to upstream Strata v0.2.31 for `strata-q4`

firemine runs upstream Strata (github.com/Niko1221/Strata) at the commit pinned in `scripts/build-strata-q4.sh` for the `strata-q4` engine
(Qwen4-35B-A3B). This directory holds the changes to it that the launcher's configuration needs, in the way `scripts/strata-patches` holds
those to the v0.2.23 checkout of `strata` and `strata-inkling` (none of which applies to v0.2.31).

- A patch is a file named `NNNN-what-it-does.patch` (four digits, then a short lowercase subject), made with `git format-patch` from a
  clone of Strata at the pin where each change is one commit.
- `scripts/build-strata-q4.sh` applies the patches with `git apply`, in name order, to a clean checkout of the pin beside the one in use, and
  leads `~/.cache/firemine/strata-q4` there when the build is done (docs/multi-engine.md, "The two folders of an engine"). A patch that does not
  apply stops the build; a changed or removed patch takes effect at the next run. Nothing else is kept in that checkout.
- Paths in a patch are those of the Strata repository (`engine/src/...`, `terminal/tools/...`).
- When the pin moves, every patch is checked against the new commit and dropped when upstream has the change.
- A patch that changes a kernel or a numerical path is checked against an independent reference, and one that claims a speed carries the
  measurement (AGENTS.md); the numbers go to `docs/amd-rdna3.md`.

| Patch | What | Checked |
|---|---|---|
| 0001-ple-table-in-anonymous-ram-pr-7986 | upstream pull request 7986, not merged by v0.2.31: `STRATA_PLE_ANON_RAM=1` with `--ple-io ram` reads the PLE table with 8 parallel `pread()` into `MAP_ANONYMOUS` memory (`MADV_HUGEPAGE`), drops the file mapping first and issues `POSIX_FADV_DONTNEED` per 64 MiB chunk: the table (20.27 GiB in the Q8_0 shard) stays in RAM and cannot be evicted by page-cache pressure (swap can). Off unless the variable is set; `--ple-io mmap` never takes it. Ported from the v0.2.26 patch on 2026-12-14: the struct members and the `docs/SETTINGS.md` row placed again by hand, and `gather_batch` takes a table in anonymous RAM as resident like a locked one (upstream's #7930, after v0.2.26, narrowed that test to locked tables; on v0.2.26 the patch's table took the hint-free path, and a hint cannot change a value) | on v0.2.26 (the patch as it was): the table in the anonymous mapping against the file-backed mapping, bit for bit, 232,768 rows 0 differ; the PLE stage of the window 3.4 -> 0.02 ms, Italian 85.0 -> 108.4 tok/s (+27.6 %) with the resident mode. On v0.2.31: overgear's numerics of the Q8 at 1,048,576 tokens, the launcher's v0.2.26 build against v0.2.31 with this patch, teacher-forced over 24 prompts (1,512 positions), KL20 0 and top-1 100 %; the parity programs `gdn_parity`, `gdn_parity_split`, `qsa_parity`, `gr_parity` and the 28 `native_expert_parity_new_*` cases pass (32 of 32); A-B-B-A no difference on any workload (docs/amd-rdna3.md) |

Dropped at the move from v0.2.26 to v0.2.31 (2026-12-14), because upstream has them: the DFlash2 drafter for the `q4_lite` geometry (pull
request 7797) and its block-input taps during prefill (7949), both in upstream's `61c21fece`, with the test `dflash2_q4lite_test` and its
CMake registration; and the lab's change that made the DFlash2 tests take the pack's geometry (upstream's merge does the same). The launcher's
DFlash2 start on v0.2.31 was measured against the v0.2.26 one with these patches: no difference on code or on the 89K-token prompt.

Data and tools that firemine keeps beside the engine are not patches: the draft vocabulary of the MTP head (`firemine/mtp_vocab`) and the
files `scripts/strata-q4-prep.sh` makes beside a model.

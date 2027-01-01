# Novelty checks

The user brings something found online and asks "is this true?". overgear answers with measurements on this machine, never with the claims of a page.
This is the path for **a published quant** that claims to be as good as the original. It is a study, not a phase. A drafter's speed is measured by
[phase 4](04-drafters.md) and [confirm](08-confirm.md). A claim that an adapter or a loop makes a model more capable **has no check built**: write
"not measured here", and do not improvise one.

**Say the limits first, before anything starts.** A duel stops the launcher's model and holds the card for its whole run: an hour or more for a model
of 30 to 60 GB, since the CPU scores the reference and then every candidate. Tell the user the hours and start when the user says. The files must be
on the disk. A file larger than the RAM is read again from the disk: slower, not unsafe.

**In mode 2 Claude runs `duel` and `duel-wait` itself, never the executor**: the executor's own requests would load its model again under the duel.
**In mode 1 the brain runs them itself**: `duel-wait <name> <job> --max-minutes <N>` in the background, with `N` above the time that the user was
told. Its next request is held until the duel has ended ([The GPU hand-off](../MODES.md#the-gpu-hand-off)). `duel` refuses the model that drives you
when it is one of the duel's files.

**Steps.**

1. **(Claude)** **Keep the claim**, quoted, with its numbers and what it compares with. It goes first into
   `~/.cache/firemine/overgear/duels/<name>/NOVELTY.md`, once `duel` has made the directory. Do not paraphrase it into something that it does not say.
2. **Choose the reference: the highest-precision file at hand.** For a quant of the original weights, the original model's Q8; for an abliterated one,
   the abliterated Q8. Compare like with like. Give every file by its explicit path, a split one by its first part.
3. **Run the duel**, with every candidate that shares the reference in one:

   ```bash
   scripts/overgear duel <name> --reference <reference.gguf> --candidate <label>=<candidate.gguf> [--candidate <label>=<other.gguf>]
   scripts/overgear duel-wait <name> <job>
   ```

   `duel` hashes every file first (about a minute for 16 GB), then prints the plan and the job. It refuses what cannot be compared
   ([overgear duel](../reference/duel.md#overgear-duel)). `duel-wait` returns 124 while the job runs: call it again. At the end, `## Files` of
   `DUEL.md` must list the files that you meant.
4. **Read `DUEL.md`**: for each candidate its size, the mean KL20 with its 95 % interval, p95, top-1 % and confident flips; then the Italian and the
   code rows; then the candidates in pairs. Near 0, with top-1 near 100 %, is the reference's own behaviour. **A difference whose interval contains 0
   is not measured**: never "a little better". Report the Italian and code rows even when the total looks good: a quant can lose one language and keep
   the average.
5. **One baseline arm for speed**, when the user wants the file: a campaign on it (`scripts/overgear new <file> --quant <Y> --context <Z>`), with
   `intake` and `baseline --engines <engine> --workloads <those of the user's record>`. `skip` quality, engines and drafters, and every phase after
   the baseline, with "speed check of a published quant". A smaller file that is not faster is no gain.
6. **(Claude)** **Write the verdict** in `NOVELTY.md`, in plain sentences: the **claim**; what was **measured** (files, reference, numbers with their
   intervals, speed, date); the **verdict**: true, partly true, not true or not measured, with the reason. Then tell the user, with what you did not
   measure.
7. **A quant of the original weights is measured here and not installed**: the chat model is always the abliterated version, and the abliteration of
   published weights is not built yet. An abliterated published file is installed by [From a name to a file](find.md).

**If it fails.**

- `duel` refuses with one line: [overgear duel](../reference/duel.md#overgear-duel) has them all.
- `<label>: <path> cannot be read, it was in the plan: ...`, `<label>: <path> changed since the plan was made ...`: plan a new duel under another
  name.
- `<file>: stopped by the memory guard: ...`, `ref_tool exited with code N`: as in [phase 9](09-numerics.md).
- To go on after a cut, `duel-run <name>` once `duel-wait` says that the job ended: it makes only what is missing. To make a step again its file must
  be deleted: **(Claude, with the user's yes)**.

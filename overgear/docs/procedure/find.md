# From a name to a file

When the user names a model and gives no file, the file comes first: `find`, `fetch`, a `duel`, and `new`. (`scripts/overgear upgrade` does all of
this by itself; this page is the way by hand.) A model that the user gave as a path starts at the duel.

**Say the limits first, before anything is downloaded.** The disk: `fetch` refuses a download that leaves under 60 GiB free, and the reference is on
the disk beside the file. The hours: the duel holds the GPU for an hour or more. Delete nothing yourself: a model file is deleted by the user.

1. **Find.** It downloads nothing.

   ```bash
   scripts/overgear find <name> "<model name>"
   ```

   `<name>` is a name of yours for this search. `FIND.md` lists the GGUF repositories, **abliterated ones first**, with each file's quantization, its
   size, and where it fits: `card` (the VRAM holds it), `card+ram`, or `disk` (a part is read from the disk for every token). Choose an abliterated
   repository, and in it the file that the user named or, when the user left it open, the ones that fit. If none is abliterated, tell the user:
   `quality` refuses such a model without the user's own words.

   The **reference** is the highest-precision file at hand, against which the duel scores the others. For an abliterated file it is the original
   model's: the `then ...` line names it, and `scripts/overgear find <name>-original "<model name>" --originals` finds it when no repository of the
   list has it.
2. **Fetch** the file, and the reference, in either order:

   ```bash
   scripts/overgear fetch <name> <repo> <quant>
   ```

   Start it in the background: these are tens of gigabytes. A transfer that breaks off is resumed, and the same command goes on after a kill. Every
   part's sha256 is checked. `--mmproj` only when the user wants the model to see pictures. The `next:` line of the second fetch is the `duel`
   command. A file of the same name that is not the listed one is never replaced: the user moves it.
3. **The duel** (**(Claude)** in mode 2), as the [Novelty checks](novelty.md) say (steps 3 and 4); then read `DUEL.md`:

   ```bash
   scripts/overgear duel <name> --reference <reference.gguf> --candidate <label>=<candidate.gguf>
   scripts/overgear duel-wait <name> <job>
   ```

   The file to install is a **candidate**: a file that is only the reference has no score, and `quality` fails it. Among several, take the lowest KL20
   at a size that fits, or the user's own choice.
4. **New**, with the first part of the file by its explicit path:

   ```bash
   scripts/overgear new <file> --quant <Y> --context <Z>
   ```

   `<Y>` is the user's word for the quantization, else the word in the file's name, else the header's. unsloth's dynamic files say `Q8_0` in the
   header of a `UD-IQ1_S` file: use the word of the name. A `<Y>` that is neither stops the campaign at `intake`. Then [phase 1](01-intake.md).

**If it fails.** All the refusals are in [overgear find](../reference/find.md#overgear-find) and
[overgear fetch](../reference/find.md#overgear-fetch).

- `no GGUF repository found`: other words of the model's name.
- `HTTP <status>`: Hugging Face did not answer: run it again.
- `<x> GiB free after the download, under the floor of 60 GiB`: tell the user what could be freed; `scripts/overgear clean` lists old builds that may
  go.
- `the download broke off at N of M bytes (...) and 8 tries did not finish it; ...`: run the same `fetch` again.

# 4. drafters

What it does: says what the model can draft with (no GPU). A drafter guesses the next tokens and the model checks them in one go, which is most of the
speed of some models. The report names the model's own **MTP head** and its draft vocabulary, a **drafter file** (DFlash2 or DSpark) on the disk that fits, the
drafters **published** on Hugging Face with the commands that fetch them, and the **arms** that the speed phases may try. Drafting is on by default
wherever it is faster, so the best drafter at hand is already in the base arm: the arms here are what the base does not cover.

**Command.**

```bash
scripts/overgear drafters <slug>
```

When the report says `MTP head: yes, no draft vocabulary ...`:

```bash
scripts/overgear drafters-vocab <slug>   # (Claude) in mode 2
scripts/overgear wait <slug> <job>       # (Claude) in mode 2
scripts/overgear drafters <slug>
```

**Expected output.**

```text
model <model id>: <path of the file>
MTP head: yes, no draft vocabulary for the tokenizer (<tokenizer>-<pre>-<tokens>.txt): scripts/overgear drafters-vocab <slug> makes it
drafter file on disk: <the launcher's sentence on why none is used>
published: <n> repositories read, <n> repositories to fetch
arms: {"drafter": "mtp"}
file: ~/.cache/firemine/overgear/<slug>/drafters/DRAFTERS.json
file: ~/.cache/firemine/overgear/<slug>/drafters/DRAFTERS.md
next: scripts/overgear decide <slug> drafters "<what you decided>"
```

**Checks.**

1. `MTP head: none` is no problem: a drafter file that fits takes its place (Muse-Glimmer-1.5-30B decodes 76 to 125 % faster with one), else the
   model does not draft. `MTP head: yes, but only <engines> run the model and their builds have no draft-vocabulary patch` is no problem either: there
   is no list to make.
2. A head with no draft vocabulary drafts slower than it can: make the list with `drafters-vocab`.
3. `DFlash2 drafter on disk` or `DSpark drafter on disk` names the one file that fits; `drafter file on disk` says why none does. To get a published one, run the two commands that the report prints
   (`find <slug>-drafters <repo>`, then `fetch`), then `drafters` again.
4. `arms` are start options for the arm files of [confirm](08-confirm.md), against the base. An empty list is no error.
5. `drafters-vocab` is a GPU job that asks the launcher for this model: as for the refusal count, nothing else may ask the launcher for another one
   while it runs. **In mode 2 `drafters-vocab` and its `wait` are (Claude)**. It writes `firemine/mtp_vocab/<name>.txt` and a line of that folder's
   README, and leaves both **uncommitted**: `adopt` commits them.
6. A list that exists is never made again: every model of the same tokenizer shares it. Deleting one needs the user's yes.

**Write in PIANO.md.** Under `## drafters`: the head and its vocabulary, the drafters published and on the disk, and the arms for phase 8. Then:

```bash
scripts/overgear decide <slug> drafters "MTP head with its draft vocabulary (made by drafters-vocab); no drafter file published for this model; arm {drafter: mtp} is the base"
```

**If it fails.**

- `overgear: intake is <status>: ...`, `overgear: <path of the file> is not registered: ...`: decide or run the intake first.
- `overgear: <url>: HTTP <status> ...`: Hugging Face answered an error: run it again. A repository that cannot be read is listed in `errors` and stops
  nothing.
- `overgear: the list of <pre> exists: <path>; ...`: nothing to do.
- `overgear: <file> stores no MTP head ...`, `<llama-tokenize> is not built: ... (scripts/build-llama.sh)` and the like: the line says what is
  missing.
- `overgear: make-mtp-vocab.py <answers|text|list> failed (exit code <n>) ...`: read the log in `drafters/vocab/`, then run `drafters-vocab` again:
  its three steps run again.
- `overgear: the GPU is reserved by <by> (<reason>) ...`: another job took the card: run it again when that ends.

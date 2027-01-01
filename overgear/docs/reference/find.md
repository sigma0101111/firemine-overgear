# Finding and fetching a model's file

## overgear find

```
scripts/overgear find <name> "<query>" [--limit N] [--originals] [--model <owner>/<name>]
```

Lists the GGUF files that Hugging Face publishes for a model, and what this machine can hold of them. It downloads no model file, uses no account, and
speaks only to `https://huggingface.co`. It writes `FIND.json` and `FIND.md` in `<lab root>/finds/<name>/`; the same name again makes them again.

- `<name>`: the find's name (lowercase letters, digits, single `-`). `<query>`: the model's name, as the site's search takes it.
- `--limit N` (8): how many repositories are read. First those of the model that is meant, and of these the abliterated ones, because chat models here
  always are.
- `--originals`: only repositories that are not abliterated: the original's file, which a duel scores the others against. It is a find of its own.
- `--model <owner>/<name>` (repeatable): the model that is meant, when its id is known.

**What it makes of the files:**

- A **quantization** is the word in the file's name (`Q4_K_M`, `UD-Q8_K_XL`, `IQ3_XXS`, `MXFP4`, `BF16`). A name with two different words says
  nothing: the file is under `other` and not offered. The parts of a split file are one quantization; one with a part missing is `incomplete`. Two
  files of one word are named `WORD` and `WORD (path)`. An `mmproj` file (the vision projector) is never one.
- `fit`: `card` (at most the VRAM less 2 GiB), `card+ram` (at most the VRAM plus the RAM less 16 GiB) or `disk` (a part is read from the disk for
  every token).
- The **reference** is the first of `overgear.find.REFERENCE_ORDER` (`Q8_0`, `UD-Q8_K_XL`, `Q8_K_XL`, `BF16`, `F16`): what a duel scores the others
  against.
- **Abliterated**: `abliterated` or `heretic` in the id, the tags or the card, or `uncensored`, `obliterated` or `heresy` in the id. Its `chain` is
  what it was made from, step by step.

It prints a line for each repository, the two `file:` lines and `next: scripts/overgear fetch <name> <repo> <Y>`, `<Y>` being the quantization that
the user asked for, then the fetch of the reference. Read `FIND.md` before you fetch.

**Which model a name means** (`overgear.choose.meant`). The site's tags say what each repository was made from. A copy (abliterated, quantized, or of
the same name) stands for its model. Of the models whose name has all the words of the query, those with an abliterated version go first, then the
most common; a longer name that was made from a shorter one goes. More than one left, or one whose own name lacks the words, is the question `name` of
an [upgrade](upgrade.md#overgear-upgrade). `overgear.find.by_card` looks for the words in the cards, for a model that no repository is called by
(`Mistral 5 Nano` is `NemoChonk-Nano-95B-A7B-...`).

Exit code 0, or 1 with `overgear: <message>`:

- `no GGUF repository found for '<query>' on Hugging Face`: nothing was found; with `--originals`, a larger `--limit` may find one.
- `<url>: HTTP <status> <reason>`: the site did not answer. Run it again.
- `no repository lists a complete quantization: FIND.md says which parts are missing`: the files are written all the same.

## overgear fetch

```
scripts/overgear fetch <name> <repo> <quant> [--mmproj]
```

Downloads one quantization that a find lists, every part, at the commit that the find saw, to `<models_dir>/<repo name>/<path>`. It runs in the
**foreground** for as long as tens of gigabytes take: run it in the background of your shell tool. `--mmproj`: also the vision projector.

- A file is written as `<file>.part`, and renamed only when its size and sha256 are those that the repository lists. A file that is there and right is
  not downloaded again.
- **A transfer that breaks off resumes by itself**: 8 tries for a file (`hf.DOWNLOAD_TRIES`), with a pause of 2 s that doubles up to 60 s. After that,
  or after a kill, the same command goes on from the `.part`.
- **A file already there that is not the listed one is never replaced**: the line names it. Move it away yourself: a model file is deleted only by the
  user's press on its name.
- **The floor**: 60 GiB must stay free after the download (`overgear.hf.FREE_FLOOR_BYTES`), else nothing is written.

It prints the `file:` lines and one `next:`, made from all that the find has fetched: the `duel` of the candidates against the reference, or the
`fetch` of what is missing. A reference is never offered for an install: it is the zero of the duel's scale.

Exit code 0, or 1: the find, the repository or the quantization is not there; the floor; a file that is another; a sha256 that does not match (the
part is removed: run it again); a transfer that broke off 8 times (the part stays); a disk that cannot be written.

## overgear board

```
scripts/overgear board [<name>] [--refresh]
```

Where the models stand on the user's reference leaderboard, OpenEvals'
[local-llm-leaderboard](https://huggingface.co/spaces/OpenEvals/local-llm-leaderboard): each published quantization as an agent on DeepSWE,
Terminal-Bench 2.1 and AutomationBench, the mean of the three out of 100. No GPU.

- With no `<name>`: a row for each language model of the launcher, with how near it is to our file (`the same quantization`,
  `... of the original weights`, `another quantization: the model's best`, `not on the leaderboard`), then the first 10 rows. `<name>`: every row of
  that model.
- The site ranks only the smallest of a model's quantizations that tie. The others keep their index: `would be 5 (hidden: tied with a smaller
  quant)` is the place that such a row would have, and why it has none.
- Its interval is 2 to 3 points each way: two rows inside each other's are not told apart.
- The copy, `<lab root>/board/index.json`, is asked for again after a day, or with `--refresh`; when the site does not answer the old one is used, and
  the first line says so.

**No phase decides from it**: it ran on other cards, in another harness, as a rule on the original weights. Exit code 1 when no row has the name, or
there is neither an answer nor a copy.

## Files of a find

`<lab root>/finds/<name>/`. A find is no campaign: it has no phases.

- `FIND.json`, `FIND.md`: what is published. `FETCH.json`: what was downloaded. `DIARIO.md`: the journal. `jobs/<job>.json`, `jobs/<job>.log`: a job
  started in it.

### NAMES.json

`finds/NAMES.json`, beside the finds: `{<their words, lower case>: <the id of a repository>}`, what the user chose in a question `name`. An upgrade of
the same words asks nothing, until the site shows that repository no more.

### FIND.json

- `query`, `written`, `originals`. `listed`: the ids of all that the search returned (at most 50), read or not.
- `models`: for each of them `id`, `model` (the model that it is), `line` (what that was made from, the nearest first), `abliterated`, `downloads`.
- `repos`: those that were read, the abliterated first:
  - `id`, `sha` (the commit that `fetch` downloads), `abliterated`, `downloads`, `modified`, `chain` (`id`, `abliterated`), `beyond` (how many words
    of its name are not the model's: 0 for a plain file).
  - `reference`: the quantization, or `null`. `quants`: `{quant: {...}}` with `parts`, `size` (bytes) and `fit`. `mmproj`, `incomplete`, `other`:
    paths and words that are not offered.

### FETCH.json

One entry for each repository and quantization: `repo`, `sha`, `quant`, and `files`: `path`, `size`, `sha256`. The file is at
`<models_dir>/<repo name after the slash>/<path>`.

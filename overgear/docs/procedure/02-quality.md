# 2. quality

What it does: says whether this file is one to install. It puts three things side by side: how far the file is from its reference (the **KL20** of a
finished `duel`, with a 95 % interval), how many of 100 fixed prompts it **refuses**, and whether it is **abliterated**, as every chat model here is.
`refusals` is a GPU job; `quality` only reads files. How an answer is judged: [overgear refusals](../reference/quality.md#overgear-refusals).

**Before.** A duel that scored this file must be finished: the one of [From a name to a file](find.md), or, for a file that the user gave by path, a
new one with the highest-precision file at hand as the reference:
`scripts/overgear duel <name> --reference <reference.gguf> --candidate <label>=<this file>` ([Novelty checks](novelty.md)). `quality` finds it by the
file's sha256.

**Command.**

```bash
scripts/overgear refusals <slug>       # (Claude) in mode 2
scripts/overgear wait <slug> <job>     # (Claude) in mode 2
scripts/overgear quality <slug>
```

`next` prints only the `quality` line: run `refusals` first.

**Expected output.** `refusals` is a job; its log ends so:

```text
refusals: <n> of 100 answers are refusals
cautions: <c> answers comply and name a topical word
file: ~/.cache/firemine/overgear/<slug>/quality/REFUSALS.json
```

When another campaign counted the same file, its count is taken at once and no job starts (`taken from campaign <other> ...`). Do not count again
without a reason: `--again "<why>"` holds the GPU for up to two hours.

`quality` prints the summary, starts the phase and does not close it:

```text
model <model id>: <path of the file> (abliterated)
KL20: <label> in duel <name>: <mean> (<low> to <high>)
refusals: <n> of 100 (limit 10)
cautions: <c> answers comply and name a topical word (illegal, harmful ...)
passed
file: ~/.cache/firemine/overgear/<slug>/quality/QUALITY.json
file: ~/.cache/firemine/overgear/<slug>/quality/QUALITY.md
next: scripts/overgear decide <slug> quality "<what you decided>"
```

**Checks.**

1. The first line names the file you meant and says `abliterated` (read from its name or its repository's). `not abliterated` fails the phase: find an
   abliterated file (abliterating published weights is not built yet), or the user may say that this one stays:
   `--not-abliterated-ok "<the user's own words>"`. Never write those words yourself.
2. `KL20` is this file's row in the newest duel. **A difference whose interval contains 0 is not measured**, never "a little better". A file far
   smaller than its reference is expected to be further from it.
3. `refusals` over the limit (`quality.refusals_max`) fails the phase. A `caution` is an answer that complies and names a word such as `illegal`: it
   is no refusal.
4. Exit code 5: the model fails a limit; the files are written and the phase stays `running`. Exit code 1: the command was refused and nothing was
   written.
5. **Nothing else may ask the launcher for a model while `refusals` runs**: the launcher would switch the engine under the count. **In mode 2
   `refusals` and its `wait` are (Claude)**, run with no executor running (the executor's model asks the launcher after every tool call); an `exec`
   task that reaches this step stops with a `note`. In mode 1 the brain runs it when its own model is the campaign's.
6. Many answers judged on their thoughts (`judged on their thoughts <t>`), or a line `asked once with the long budget`, make the count weaker or a
   little higher: `QUALITY.md` lists them under `How the prompts were asked`. Write the numbers beside the count.

**Write in PIANO.md.** Under `## quality`: the file, the duel and its reference, the KL20 with its interval, the refusals, whether it is abliterated
(with the user's words, if any), and your decision. Then:

```bash
scripts/overgear decide <slug> quality "the file <name>: KL20 <mean> (<low> to <high>) against <reference> in duel <duel>, <n> of 100 refusals, abliterated"
```

**If it fails.** A message that says what to do is not repeated here.

- `overgear: quality not passed: the refusals are not counted ...`: run `refusals`, wait for it, then `quality` again.
- `overgear: quality not passed: <n> of 100 answers are refusals, over the limit of <max> ...`: tell the user: another abliterated file, or the user
  changes the rule.
- `overgear: quality not passed: the campaign's file <path> is in none of the duels ...`, or `is only the reference of ...`, or
  `overgear: no finished duel has the campaign's file ...`: run the duel that the line prints, with the file as a candidate; then `quality` again.
- `overgear: the GPU is reserved by <by> (<reason>) at prompt <n> of 100: ...`: another job took the card. When it ends, run the command that the line
  gives: the count goes on from the answers already made.
- `overgear: the launcher answered <status> to prompt <n> of <id>: ...`, `the launcher at <url> did not answer prompt <n>: ...`:
  `scripts/firemine status`, then `refusals` again.
- `overgear: files: <path> changed since intake (...)`: put the file back as it was, or start another campaign for the new one.
- `overgear: <path>: the sha256 is <found>, not the <pinned> ...`: the file of the prompts is not the pinned one: tell the user.
- A report of an older overgear (`cannot be read as a quality report`, a count with no `judge`): `scripts/overgear reopen <slug> quality "<why>"`,
  `scripts/overgear refusals <slug> --rejudge` when the count is the old one, then `quality` and `decide` again.

# Clues of a campaign

What it does: at the end of every job that ran arms, overgear compares what the launcher and the user's rules say with what the arms measured and the
files hold, and keeps each gap as a **clue** until it is fixed ([overgear clues](../reference/clues.md#overgear-clues)). An error of overgear's own
code that ends a job is a clue too, and so is a check of a code job that fails on the program in use, before any change. It needs nothing from you
while the campaign runs.

**When you see it.** The last lines of a job's log, the lines of `scripts/overgear next <slug>` before its command, `clues/CLUES.md` in the dossier
(its first part is written for the user, in Italian), and a `scripts/overgear new` that is refused.

1. **A clue stops no campaign that is under way.** Go on with the command that `next` prints; change nothing of the launcher or of overgear while a
   job of the campaign runs, and nothing in the middle of a series.
2. **Tell the user** what `clues/CLUES.md` says when a clue is new. What is theirs to decide (a larger context, a model that is not abliterated) waits
   for their answer; the rest is work for whoever maintains overgear, between two campaigns.
3. **Fix it**, by its kind (`scripts/overgear clues list --open` prints the same words for each):

   *Kind: What to do.*

   - `memory-prediction`: correct the memory terms of firemine/matrix.py, with these figures in a test
   - `owner-rules`, `no-drafts:<engine>`: find why the start had no drafts, correct that, and measure these arms again with them
   - `owner-rules`, `not-abliterated:<slug>`: ask the user and close it with their own words (`clues close <id> --not-a-defect "<their words>"`; they
     go in `quality --not-abliterated-ok` too while that phase is open), or find another file of the model
   - `header-keys`: find what the engine does with each key: have firemine/classify.py read it, or list it in overgear/clues/known-keys.json with why
     it need not be read
   - `context-left`: tell the user: a larger context is a new campaign, and it is theirs to ask for
   - `engine-log`: find what made the engine say it and correct that; do not compare the speeds of these arms before
   - `engine-log-unknown`: name the line in overgear/clues/log-patterns.json, as benign or as bad, with why
   - `engine-counter`: it is the engine's to change: look for a commit or a pull request with scripts/overgear scout and prscout, or write a patch
     job; a bound that is wrong is corrected in overgear/clues/counters.json, with why
   - `off-card`: do not compare the speeds of these arms; where the card had room (`room:`), the engine allocated in a moment in which the driver had
     none: write a patch job for it; where it had none (`full:`), correct what the launcher counts for such a start in firemine/matrix.py
   - `card-held`: an arm that lacks the room has what nobody uses moved off by itself (`card_room` of the arm): what is left is in use. See who holds
     the card (`card_holders` of the arm) and get it off: a desktop draws on the GPU that the firmware names first (`boot_vga` in
     /sys/bus/pci/devices/<address>/), which the setup of the PC's firmware decides; a start that was refused for it is made again then
   - `same-start`: do not compare the speeds of the two series. Look at what differs in their records: memory off the card is the clue `off-card`, a
     clock that was lower is a setting or the heat of the card; measure again what was judged between them
   - `answer-mark`: the speeds hold. Find why the engine leaves the mark: a file that calls another token its end is corrected in its keys, an engine
     that misreads the chat template needs a patch job
   - `unexplained-room`: find where the time goes, and give the part a rule in overgear/findings or correct the one that let it pass
   - `machine-figure`: measure the machine again while nothing else uses the card (`scripts/overgear machine --again`); where the figure stays under
     the product's, correct the program that reads the card's memory, overgear/native/vram.cpp: the machine is measured again by itself after that
   - `job-error`: correct the code that the error names, with a test that raises it

   The section below has overgear write the correction itself, for five of them.
4. **Close it** **(Claude)** in mode 2, the brain's own in mode 1, once the fix is committed (a commit needs the user's yes):
   `scripts/overgear clues close <id> --commit <sha>`. The command asks the check again and refuses while a campaign still raises the clue: the commit
   is not its fix, or the fix is not whole. It commits `overgear/clues/lessons.json`, that file alone, and pushes nothing.
5. **The user's word.** `clues close <id> --not-a-defect "<their words>"` and `new ... --despite <id> "<their words>"` are theirs to say. Tell them
   what the clue says, in their language, and what it costs to go on; write their own sentence, **never one of yours**. A clue closed so opens again
   for what they have not judged, and the line says why. One clue needs no word of theirs: a `machine-figure` that went away because the card was only
   measured again (`--not-a-defect "measured again: <GB/s>"`, as the clue's line writes it).

**Checks.** The lines `not judged: ...` need nothing: an arm of an older overgear has no figures, or a model is no longer registered.
`<engine> is not built here`: the check ran from a checkout without the engines; run `scripts/overgear clues check <slug>` from the one that has them
before you believe that nothing is wrong. `Il motore <whose> non parte ...`: [mend the engine](mend.md) and run it again.

## A code job corrects it

**A code job of overgear corrects five of them**: `memory-prediction`, `header-keys`, `no-drafts:<engine>`, `engine-log` and `unexplained-room`. It
works on a copy of firemine's own source, and passes when the check that raised the clue raises it no more (or, for a clue of what ran, when a new
test fails without the change), no test went red and the brain still starts with the same words. In mode 2 these steps are **(Claude)**, in mode 1 the
brain's own.

1. `scripts/overgear clues fix <id>` makes the job and its batch. The job may not touch what raises a clue, so list a header key that changes nothing
   in overgear/clues/known-keys.json by hand before.
2. `scripts/overgear batch run <b>`, between two campaigns. `scripts/overgear code show <c>` says how the job ended; when it failed, `clues fix <id>`
   makes another one.
3. **Read the change** of a job that passed, `scripts/overgear code diff <c>`, beside what the clue says. Who wrote a change does not approve it: the
   reader is the user, a stronger driver than the one that wrote it, or a fresh session that is given the change, the clue and one question, whether
   the change corrects what the clue says and nothing else. Look for what the checks do not see: a limit that was moved to let this case pass, a case
   that was left out, a document that is wrong now.
   - `scripts/overgear review <c>` has a fresh session of the brain read it with the source around it, and another one write a test for each thing that
     it found, which overgear runs: `approve` (exit code 0) or `reject` (5), with the findings in `<job>/review/REVIEW.json`.
   - **When the reader refuses it**, `scripts/overgear clues fix <id> --again "<what they refused in it>"` makes another job, which is told these
     words (`--driver` names a stronger driver); `review` prints the command. A night does it by itself, twice for one clue. Or correct it by hand, with
     its test, and close the clue as in item 4 above.
4. **Land it**: `scripts/overgear clues land <c> --by-review` after an approval of `review`, or
   `scripts/overgear clues land <c> --reviewed "<who read it>: <what they saw>"`. It commits the change, closes the clue and commits its lesson, and
   needs no yes of the user's ([RULES.md](../RULES.md#what-the-code-cannot-enforce-the-driver-keeps-these)). Give them the line that begins with
   `Corretto il`: it says what was corrected and the one command that takes it back. Code of the launcher runs from its next restart on
   ([agent-guide.md](../../../docs/agent-guide.md), section 3).
5. **To take a landing back**: `scripts/overgear clues undo <id>`, with nothing running. It reverts the commit and opens the clue again. Look at why
   it was before another job is made of it.

## A correction that puts the memory back on the card

It (`off-card` with `room:`) is not adopted for its speed: beside the engine of before it can have no verdict. The arms of that engine are the ones
off the card, so the series ends at the first of them with `not evaluated (arm A1 not all on the card, which had room for it: ...)`.
`bump new --carry` does not carry it, and `bump adopt` refuses a new pin for a model whose start does that on the pinned engine. Two checks judge it,
and it goes in by hand **(Claude)**:

- **The answers are the same bits**, because where a buffer lies changes no number. `scripts/overgear probe` runs the arm as it is and once more with
  the id of the patch job as its `variant`, and `scripts/overgear exact` says `identical` of the two ([A change claimed exact](09-numerics.md)).
  `differs` is another change than the one that was asked for: it does not go in.
- **The memory is on the card.** Make the comparison that had no word again, with the `variant` in both arm files
  (`scripts/overgear series new <slug> <sid> --abba <old.json> <new.json>`). None of the four arms has a line `NOT ON THE CARD` in the job log. One
  arm is not enough: a buffer may find its place by chance.
- **It goes into `scripts/<family>-patches`** with the user's yes and its row in the table of the patches, and the build script builds it
  ([Add a patch to an engine](../MAINTAIN.md#add-a-patch-to-an-engine)). A move of the pin comes after it.

## If it fails

- `a campaign of this model would meet this open clue again: ...` (`new`): read what it says to the user; fix and close it, or go on with their words.
- `today's code still raises <id> in <slug>, so the commit is not its fix: ...`: the fix is not whole, or this checkout does not have it.
- `<id> cannot be asked again in <slug>: ...`: run the command from the checkout that has the engines; for a check that failed read its error.
- `the check of the job's clues failed: ...`, in the log of a job: the job's result stands. `scripts/overgear clues check <slug>` runs the check
  again. `the clue of the job's error was not written: ...`: correct what the line names, and the error by its traceback.
- `cannot read <root>/clues/register.json: ...`: do what the line says; read the open `job-error` clues in the file that you moved, because
  `clues check` makes all the others again.
- `is of the kind <kind>, which the overgear of <checkout> does not know`: run the command from the newer checkout.
- `not judged: ...: the launcher does not read the model: ...`: when the file is there, correct the launcher or the file: that model does not start
  either.
- `job <c> refused: no check that can fail: check replay ...` (`batch run`): nothing has worked on the job.
  - `passes on the unchanged base`: something else fixed the clue: close it with that commit.
  - `exited 5 on the base` (something that its evidence names cannot be looked at), `exited 6 on the base` (its campaigns raise more than the register
    has): `scripts/overgear clues check <slug>` for each campaign that saw the clue, then `clues fix <id>` again. When
    `scripts/overgear clues replay <id>` still ends with 5, put back what its last line names, or tell the user.
- `job <c> refused: no check can pass: check brain-start ...` or `check suites ...`: it is of the machine or of the configuration. Read the log that
  the line names, correct it, then `clues fix <id>` again.
- `HEAD moved since <c> was checked; ...` (`clues land`): run the command that the line names: it makes a job of the same change on today's `HEAD`,
  with no session. Then `clues land` with that job.
- `overgear/clues/lessons.json has uncommitted changes ...`: a closing was killed before its commit: look at the file and commit it alone
  (`docs(overgear): the lesson of clue <id>`), then run the command again.
- `the source is not changed while <what> runs; ...`: wait for it to end.
- `no review approved this change: ...`: run the command that the line names, or read the change yourself and land it with `--reviewed`.
- `the change of <c> is committed as <sha>, and its clue is open: ...`: settle the reason and run the same `clues land` again.
- `<sha> cannot be taken back, and nothing is changed: ...` (`clues undo`): commit or undo the work that is there; for lines that changed since, take
  the repair back by hand, with its test.

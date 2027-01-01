# Speed from the outside: pull requests and other engines

Both searches use the network and no GPU, and neither builds anything. What they find is written and measured by strangers: a figure is somebody's
word, on their file, context and machine, and never a verified gain.

## Open pull requests of an engine's upstream

What it does: asks GitHub for the pull requests of an engine's upstream that name the architecture, the model or this card, reads their comments, and
ranks them by the evidence of a gain on this card ([overgear prscout](../reference/scout.md#overgear-prscout)). The engine of Mistral 5 Nano was such
a pull request, twice as fast on this very card, and the scout of merged commits could not see it. You come here when no engine runs an architecture,
before a research night, and when the user names one.

**Command.**

```bash
scripts/overgear prscout <family> --arch <arch> --model-name "<model name>"
```

Give both names, or a crowd of pull requests about other models comes back. Without `GITHUB_TOKEN` GitHub allows 60 requests an hour, and one family
costs about 25: run one family at a time. After `STOPPED:` wait for the time that it says.

**Checks.**

1. Read `PRSCOUT.md` from the top: what was asked, what was not read (`Stopped`), the ranking. Read the quoted line, not the rank.
2. Every answer is about one head commit: when the head has moved, it is a different thing.
3. `patch` may become a port job after the gate below. `engine` and `too big` need the user's decision.

**The gate.** The code of a pull request is built and run only after a static security review of that exact commit and the user's yes. In this order:

1. Tell the user what you found: the pull request, its repository and commit, the line that measures it, its author, and that it is unreviewed code.
2. Ask whether that exact commit may be reviewed. No yes, no further step: fetch, build and run nothing.
3. With the yes, a static review (the build files first, then every place that opens files, sockets, processes, the environment or libraries),
   recorded in the README of the family's patch directory as
   [scripts/strata-nemochonk-patches/README.md](../../../scripts/strata-nemochonk-patches/README.md) does. Nothing is built or run while reading.
4. Ask for the yes to build and run it. Then it is ported or built, and measured like any other change. A job of that code enters through
   `scout make`, or through `code new` of a `port` job that names the upstream `commits`, each with its review row. Never make a `patch` or `fix` job
   out of the diff to get round that: it is forbidden.

**Write in PIANO.md.** The report's id (`prscout rN`), what the user answered at each step, and the review's file.

**If it fails.**

- `STOPPED: the core rate limit of GitHub is at <n> of 60 until <time>`: run again after that time; what was read is kept.
- `STOPPED: the budget of <n> requests (--max-requests) is spent`: raise `--max-requests`, or lower `--detail`.
- `STOPPED: GitHub did not answer (...)`, `GitHub answered HTTP <code>: ...`: try later.
- `overgear: <path> has no card for 'gfx<nnnn>'`: the card has no row in `overgear/prscout/cards.json`: add one, with a test.

## Engines that are not here

What it does: lists the engines that this repository does not know and that other people run a model on, by what they wrote on Hugging Face and
GitHub, and puts the fastest beside ours ([overgear strangers](../reference/scout.md#overgear-strangers)). The nights ask it once a week for each
installed model. You come here when `improve` has found nothing more, when the page of a night names an engine, and when the user or anybody else
names one.

**Command.**

```bash
scripts/overgear strangers "<model name>"
```

**Checks.**

1. Read `STRANGERS.md`, first the row beside ours, then the engines measured on this card or its family. Then the source's own page: which cards it
   runs on, whether the files fit in 24 GB with the user's context and the drafter, whether an abliterated file exists, whether the source can be
   read, and its licence.
2. Compare like with like: the same context, one request at a time, a card with the same speed of memory. A figure for eight requests together is no
   speed of a chat.
3. An engine that cannot serve here goes into `overgear/strangers/known.json` under `judged`, with the day, the reason and, when the reason may pass,
   the day to look `again`. Commit it: the nights do not name it again.
4. An engine that somebody named and that nobody can judge today goes under `leads` at once: the day, the `source`, the reason, and the `italian`
   sentence for the page. Commit it: every morning names it until it is judged. Then take it out of `leads`.

**The gate.** The one of an open pull request, above. The files of a model in an engine's own format are downloaded only when that engine is taken.

**If it fails.**

- `overgear: <words> names no model`: write the model's name, not only a quantization or a format.
- `overgear: <url>: HTTP <code> ...`: try later: the last look stands.
- `overgear: GitHub was not searched for <words>: ...`: its limit is spent or it did not answer. Try after the time that it says;
  the last look stands.
- `overgear: cannot read <path>: ...`: `known.json` is broken: `python3 -m unittest tests.overgear.test_strangers` says where.

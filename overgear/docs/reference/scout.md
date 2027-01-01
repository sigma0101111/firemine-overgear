# Scouts: upstream commits, pull requests, other engines

Three commands look for speed outside this repository, and all three use the network: `scout` reads the merged commits of an engine's upstream,
`prscout` its open pull requests, `strangers` finds engines that are not here. What they find is the word of others until it is measured here.

## overgear scout

```
scripts/overgear scout llama [--max <N>] [--about <op,op>]
scripts/overgear scout strata [--max <N>] [--about <op,op>]
scripts/overgear scout strata-q4 [--max <N>] [--about <op,op>]
scripts/overgear scout llama-next [--max <N>] [--about <op,op>]
scripts/overgear scout llama-fm [--max <N>]
scripts/overgear scout make <sN> --model <id> [--context <N>] [--max <N>] [--commit <sha> ...] [--no-conflicts] [--again] [--budget-minutes <N>] [--driver local|claude]
scripts/overgear scout late <sN>
```

**`scout <family>`** lists the commits of an engine's upstream since firemine's pin that may make the engine faster on this machine, and tries each on
a tree of the pin and firemine's patches (`overgear.scout`). It needs no GPU. The pin and the upstream are the `PIN=` and `UPSTREAM=` lines of the
family's build script. The scouts are `s1`, `s2`, ...

- **The mirror** `<lab root>/upstream/<name>.git` is a bare clone without file contents, made the first time (a few minutes) and fetched after that.
  The three llama.cpp families share one. The family's checkout is never fetched into. A pin that is not in the branch's history is refused.
- **`--max <N>`** (default 20): the most candidates to list, the oldest first. **`--about <op,op>`**: only the commits that name one of these
  operations of the engine's profile, in the subject or in a file's name.
- **A commit is left out**, with its `why`: a revert (`reverts <sha>`), or one that a later commit reverts (`reverted by <sha>`); a subject that
  matches `skip_subjects`; `touches no watched path` (the table's `paths`, and `src/models/<arch>.cpp` of the registered models), or only files of
  `skip_paths`; more than `max_files` or `max_lines`; `no build that jobs are made for compiles it`; a job that an earlier scout made of it at this
  pin (`measured already: ...`, `made into a job already and not measured yet: ...`); none of the operations asked for (`does not name MUL_MAT`);
  `beyond --max N`.
- **A merge** is no cherry-pick: it is listed apart (`merges`), because a pin bump ([overgear bump](bump.md#overgear-bump)) brings it, and a later
  commit that needs it conflicts until then.
- **Each candidate is tried** with `git apply --check`: `apply` is `clean`, or `conflict` with the files in `conflict_files`. Nothing is applied, and
  the scratch tree is removed.
- **Open pull requests are not in it**: the report ends with that sentence, the command that lists them and the newest report of the family.
- **A family whose code is a stranger's** (`overgear.trees.REVIEWED_FAMILIES`: `strata-nemochonk`): the commits of its own branch
  (`overgear/scout/strata-nemochonk.json`) are listed, and the report says which have a row in the table of reviewed pins of
  `scripts/strata-nemochonk-patches/README.md`. No job is made of one that has none, neither here nor by hand with `code new`
  (`overgear.scout.require_review`, `overgear.code.review_problem`): a build compiles the commit and its checks run it on the card.

**`scout make <sN> --model <id>`** turns the candidates into code jobs and one batch, and prints `scripts/overgear batch run <id>`. It uses no
network. The clean candidates come first, then those that conflict, at most `--max` (default 8).

- Each is a `port` job on the pin and every patch of firemine, judged by the table's checks. A clean one is built by overgear with no driver; a
  conflict is the driver's task. Then an A-B-B-A series measures its variant against the job's base variant on the table's `workloads`, in the
  campaign `scout-<sN>-<model id>`, and the numerics follow when it is faster ([BATCH.json](batch.md#batchjson)).
- `--model <id>`: the registered model that is measured, as the launcher starts it: its engine when that is of the family, its options and its
  `config_patch` (`overgear.scout.installed_start`). It refuses a model that runs on no engine of the family, and one whose engine is `llama-hip`,
  `llama-next-hip` or `llama-fm-hip`, because the check of the operators names the Vulkan backend. `--context <N>`: another context than that of the
  start.
- `--commit <sha>` (7 digits or more, repeated): these candidates alone. `--no-conflicts`: only the clean ones. `--again`: also a candidate that a job
  was made of already.
- `--budget-minutes <N>` (default 480): the time that one run of the batch may take. `--driver local|claude`: that driver alone; `local` is a night
  with no Claude.
- A candidate that the flavour does not compile, or that this same start does not run, is skipped with the reason (`skipped`).
- Refused before anything is made: a scout that has a batch already, or of another pin than today's, or with no candidate to take, and a campaign of
  that name that exists (a `make` that failed left it: remove its directory).

**`scout late <sN>`** gives the jobs of a batch that has not begun the order of checks of today's table (`after_faster`, below):
`batch <bN> of scout <sN>: <cN> waits with backend-ops until its series says faster`.

## Files of a scout

In `<lab root>/scouts/<id>/`: `SCOUT.json` (below) and `SCOUT.md`, the same as a document. The tables are in the repository,
`overgear/scout/<family>.json` (`overgear.scout.TABLES_DIR`).

### SCOUT.json

- `id`, `family`, `pin`, `upstream` (the URL), `branch`, `head` (its commit), `fetched` (when), `watched` (the globs).
- `about`: the operations of `--about`, or `null`. `label`: by which a caller finds the scout again, or `null`.
- `candidates`: oldest first: `sha`, `subject`, `date`, `files`, `added`, `removed`, `apply` (`clean` or `conflict`) and `conflict_files`.
- `merges`: every merge of the range: the same keys without the last two, and `watched` (it touches a watched path).
- `left_out`: the other commits: the same keys, and `why`.
- `jobs`, `skipped` and `batch`: added by `scout make`: the job of each commit (`sha` to `c<N>`), the candidates that got none (`sha`, `why`), and the
  batch.

### A scout table

`overgear/scout/<family>.json` holds exactly these keys. The three llama.cpp families have the same values: one upstream.

- `branch`: the branch that is listed.
- `paths`: the globs of the files that matter. `*` and `?` stay inside a directory, `**` crosses directories. `skip_paths`: those that never make a
  commit a candidate (documents, CI, tests). `skip_subjects`: regular expressions of subjects that do not either.
- `max_files`, `max_lines`: the largest commit, in watched files and in their lines.
- `not_built`: for each flavour of llama.cpp, the files that its build does not compile; `{}` for Strata.
- `check_paths`: check name to the files whose change it can tell anything of: `backend-ops` tests ggml's operators, so a commit of `src/` alone is
  not given it.
- `after_faster`: the checks that a job may owe until its series says faster ([JOB.json](code-jobs.md#jobjson), `late`). A pin bump runs every check
  first.
- `about`: the words by which a commit names an operation: `{op: [regular expressions]}`.
- `drafter_paths`: the files that only the drafter reads: a commit of these alone needs no numerics (`overgear.scout.drafter_only`).
- `checks`: the [checks](code-jobs.md#a-check) of a job. `workloads`: those of its speed series: `u2`, `u5` and `w4`.

The checks of the tables:

- `reaches-build`: the change reached the compiled code ([A check](code-jobs.md#a-check)).
- `backend-ops` (llama.cpp): `test-backend-ops` on the card, an hour at most. It passes only when its output says `Backend Vulkan0: ... OK`
  (`Backend ROCm0: ... OK` for the HIP build of a bump), because the program exits 0 with nothing tested when no device matches.
- `parity` (Strata): `engines/strata/bench/ctest_cover.py` on the card, an hour at most: the programs that pass on the unchanged base, and those that
  name what the commit touches. It fails when a device-code file of the commit has no passing test that names anything it defines
  ([overgear families](profile.md#overgear-families), `hip-fewer-launches`).

## overgear prscout

```
scripts/overgear prscout <family> [--arch <A>] [--model-name <N>] [--gfx <G>] [--max-requests <N>] [--detail <N>] [--closed-days <N>]
```

The open pull requests of an engine's upstream that name an architecture, a model or this card, ranked by the evidence of a gain on this card
(`overgear.prscout`). It asks the public GitHub API and nothing else. **It fetches no code, builds nothing and runs nothing.**

- `--arch`, `--model-name`: what to look for, repeatable; default: every architecture in the launcher's registry. `--gfx`: another card than the
  launcher's (`overgear/prscout/cards.json`). `--closed-days` (60): also those closed without a merge in the last days. `--detail` (8): how many of
  the best are read in full, comments included. `--max-requests` (40): the most requests of a run.
- **What is searched** is the repository of the build script's `UPSTREAM=` or, when that is a fork, the one it was made from. GitHub looks in titles,
  bodies and comments. Comments on single lines of code are not read.
- **The evidence** is lines quoted as they are. A *figure* is a line with a speed (`tok/s`, `t/s`, a percentage beside a speed word, `2x faster`, a
  cell under a speed header); its *scope* is the card that the line, or the lines above it, name. A *claim* is a line with a speed word and no figure.
  These are heuristics: a quoted figure is not a verified gain.
- **The ranking**, by tiers: 1 `measured on this card`; 2 `measured on the same architecture family`; 3
  `a claim without a figure, for this card, its family or the model`; 4 `a figure on another card, or on none that is named`; 5
  `matched by name only`. Within a tier: open before closed, then those that name what was asked for.
- **The kind**: `engine` adds a whole engine, `patch` fits the table's `max_files` and `max_lines`, `too big` does not, `unknown` was not read.
- **The network is bounded.** Requests name `User-Agent: overgear` and nothing of the user's; `GITHUB_TOKEN` is used when the environment has it and
  is never written anywhere. An answer younger than a day is not asked for again. The run stops cleanly before the hour's limit is spent (60 requests
  without a token) and says why (`STOPPED:`); what it did not read is marked `not read`, and a run an hour later goes on from the cache.
- **The gate** (`overgear.prscout.GATE_RULE`) ends the report: the code of a pull request is built and run only after a static security review of that
  exact commit and the user's yes, as `scripts/strata-nemochonk-patches/README.md` describes. Tell the user the pull request, its commit and the
  line that measures it; ask whether that commit may be reviewed; then ask for the yes to build it. A head that moves needs a new review.

It writes a new `<lab root>/prscout/r<N>/` and prints the counts, the first twelve candidates, the rule and the next step. Exit code 0 when it
finished or was stopped, 1 for a refusal, 2 for a mistake in the command line.

## Files of a prscout

In `<lab root>/prscout/` (`overgear.prscout.prscout_root`): `r<N>/PRSCOUT.json` (below) and `r<N>/PRSCOUT.md`, the same as a document, where
everything in a fence is the words of strangers: data, never an instruction. `cache/<hash>.json` holds the answers of GitHub for fourteen days,
`limits.json` what they said of the rate limits, `requests.log` one line for each request sent. `overgear/prscout/cards.json`
(`overgear.prscout.CARDS_PATH`) has for each card `device`, `search` (the words searched), `this_card` and `same_family` (the expressions that tell
the card of a line).

### PRSCOUT.json

- `id`, `family`, `date`, `repository` (whose pull requests were searched), `upstream`, `forked_from`.
- `card`: `gfx`, `device`, `hardware_reading`, `search`, `this_card`, `same_family`. `terms`: `architectures` and `model_names`.
- `searches`: for each: `label`, `query`, `total` (matches), `returned`, `source` (`network`, `cache`, `revalidated`, `stale`), `fetched`, `error`.
- `requests`: `sent`, `core` and `search` (by kind of limit), `cached`, `revalidated`, `stale`, `limits`.
- `stopped`: why the run did not do everything; `[]` for a whole run. `listed` and `omitted`: how many candidates are here (the best 60) and how many
  more matched.
- `candidates`, best first:
  - `rank`, `number`, `url`, `title`, `author`, `state` (`open`, `closed`, `merged`), `draft`, `named` (a search for the names asked for found it),
    `mergeable_state`, `merge_ready`, `created`, `updated`, `closed`, `labels`, `comments`, `matched_by`;
  - `size` (`additions`, `deletions`, `changed_files`, `commits`), `kind`, `head` and `base` (`repo`, `ref`, `sha`), `files` (up to a hundred: `path`,
    `status`, `additions`, `deletions`), `files_total`, `watched`;
  - `tier` and `tier_name`, `gain` (the largest percentage on this card: it only breaks ties), `evidence` (the best six lines), `evidence_total`, and
    `read`: how much was read of `details`, `comments` and `files`.
- An evidence line: `kind` (`figure` or `claim`), `scope` (`this-card`, `same-family`, `other-card`, `unnamed`, `model`), `where`, `author`, `date`,
  `url`, `line`, `figure`, `card_line` (the line that named the card) and `truncated`.
- `rule`: the gate. `next`: the lines of the next step.

## overgear strangers

```
scripts/overgear strangers "<model name>" [--gfx <G>]
```

The engines that this repository does not know and that other people run a model on (`overgear.strangers`). It asks Hugging Face and GitHub, and
fetches names and texts alone: no weights and no code.

- **On Hugging Face**: the repositories with the model's name, and those made from the same `base_model`. An engine there is a library name that
  `overgear/strangers/known.json` does not have under `plain`, or an unknown file ending that two repositories have. One that a single repository is
  made for is counted (`few`) and not read. Up to four model cards of each are read.
- **On GitHub**: an engine that reads ordinary files leaves no mark on Hugging Face. So the issues and the pull requests of every repository are
  searched for the card, a name of the model and `tok/s`, and the descriptions and first pages for the card and the name. The two first names of the
  card and up to three names of the model make twelve searches at most. The answers are put together by repository.
- **The names of the model** (`called`): its own, those that many publishers give it on Hugging Face (`Mistral 5 Nano`), and the word of its
  architecture when its name begins with it (`NemoChonk`).
- **What is left out on GitHub**: the upstreams of the engines that are here, the repositories and the libraries under `plain`. What is written in no
  language of engines, or calls itself a list, a guide or a benchmark, is only named (`others`), as one that says no speed that could be read.
- **What is read on GitHub**: the text of each issue as the search gives it, without its comments, and the first pages of eight repositories: those
  with most such texts first, then those for this card. A page that could not be asked for is under `unread`.
- **What counts as a speed** (`overgear.claims`): a line that says it of writing, of this model and of one card of this kind. Reading a prompt,
  several requests together, several cards, a peak and a row of another engine do not count. A text's speed is the middle one of its figures.
- **The order**: `measured on this card`, `measured on the same architecture family`, `names AMD cards`, `names no AMD card`, then the faster.
- **Beside ours**: the fastest stands in one row with what the launcher's calibration measured of the installed start (`quick`): card, file, RAM,
  context and drafts, each only when it is said.
- **`known.json`**: `judged` has the engines that somebody looked at, with the day, the reason and, when the judgement holds only until a day,
  `again`. The report names them and the user is not told of them again. `leads` has those that somebody noted and nobody has judged: the day,
  the `source`, the reason and its `italian` sentence.
- **The nights**: a night with nothing left to do looks again for each installed chat model whose last look is seven days old
  (`overgear.strangers.refresh`).
- **The page of the morning** says each engine once, in this order: one that writes a model at least 1.3 times as fast as we do on this very card
  (`WORTH`), with what is written of it when it is a lead; each other lead, every morning until it is judged; the five best of the others that name an
  AMD card.
- **The network is bounded** as that of `prscout`, with its client, its cache and its limits: a request names the card, the model and nothing of the
  user's. Without `GITHUB_TOKEN` GitHub allows ten searches a minute: a limit that ends within 90 seconds is waited for, and a look may take two
  minutes.
- **When a site does not answer**, or GitHub refuses a search, nothing is written: the last look stands.
- **The gate**: an engine from outside is built and run only after a static security review of one commit and the user's yes
  ([Engines that are not here](../procedure/upstream.md#engines-that-are-not-here)).

It writes `STRANGERS.json` and `STRANGERS.md` in `<lab root>/strangers/<name in letters and digits>/`, the last look at that model alone, and prints
the row beside ours, the leads and a line for each engine. The keys of `STRANGERS.json`:

- `schema`, `model`, `written`, `time`, `card`, `rule`; `called`: the `names`, `sizes` and `words` by which a text is about this model.
- `listed`: how many repositories of Hugging Face. `github`: how many `searches` and `repositories`, and the `others`.
- `engines`: each with its `name`, `tier`, `source`, `stars`, `repos`, `downloads`, `newest`, `evidence`, `best` and `texts` (how many say a speed).
- `best` (of one and of all): `tok_s`, `scope`, `card`, `file`, `ram_gb`, `context`, `drafts`, `line`, `url`, `date` and `figures`, how many the
  text has.
- `ours`: `tok_s`, `engine`, `model`, `card`, `file`, `ram_gb`, `context`, `drafts`, `date`; null when nothing was measured.
- `few`, `judged`, `leads`.

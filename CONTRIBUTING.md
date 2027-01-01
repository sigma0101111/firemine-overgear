# How to propose a change

Thank you for looking at firemine. Everybody may propose a change: a bug fix, a measurement on another card, an engine
option, a better sentence in a document. One maintainer reads the proposals, so an answer can take a while.

What you propose is taken in **the way you made it**: your commits go into the project with your name, your address,
your date and your words. If something has to change first, you are asked to change it; it is not rewritten behind your
back.

Before you start, two things to know:

- The project is source available, not open source: [what you may do with it](docs/legal/README.md).
- You keep the copyright of your work, and you give the project the right to use it for ever, also in permissions that
  companies may pay for: the [Contributor Agreement](docs/legal/CONTRIBUTOR-AGREEMENT.md), one page, plain words first.
  If you do not agree with that, please open an issue and describe the idea instead.

## Three ways

1. **An issue**: a bug, a question, a card that you tried, a model or a card that you would like to see supported. Use one
   of the three forms. For a security problem use [SECURITY.md](SECURITY.md) and not an issue.
   The report of a card that you tried needs no agreement and no signature: paste what `scripts/firemine report` prints
   into the form "I tried it on my card". [The README](README.md#try-it-on-your-card) has the way there.
2. **A pull request**: copy the repository, make a branch from `main`, commit, open the pull request, fill in its form.
3. **A patch file**, when you cannot or do not want to use the site's pull requests: make it with
   `git format-patch --stdout main..your-branch > my-change.patch` and attach it to an issue. A plain `git diff` is not
   enough, because it does not say who made it.

For a large change open an issue first and wait for a word on it, so that you do not work for nothing.

## The change

- One subject for each proposal. Small commits that each make sense alone are easier to take in than one large one.
- A commit subject says what kind of change it is and where: `fix(launcher): the port is free again after a failed start`
  ([Conventional Commits](https://www.conventionalcommits.org/)).
- A branch without merge commits. If `main` has moved, use `git rebase main`.
- Plain text files in UTF-8. No binary files (the pictures in `docs/images` are the maintainer's), no symbolic links, no
  submodules: they cannot be read in a review and are refused. No models.
- The launcher uses only Python's standard library. A new dependency needs a very good reason; say it.
- A fix comes with a test that fails without it. A claim about speed comes with numbers: the card, the driver, the
  engine, the model file, the commands, the runs before and after, the worst runs too.
- Code or text of somebody else: say whose it is, where it comes from and under which licence, in the pull request and in
  [THIRD_PARTY.md](THIRD_PARTY.md).
- If a program wrote a substantial part of your change, say so. You have to understand what you send.
- No personal data other than your own name and address in the commit: no home folders, names of machines, addresses, keys. Look into logs before you attach them.

## The tests

They need no graphics card and no model.

```bash
python3 -m unittest discover -s tests/launcher -t .    # the launcher: a few minutes
python3 -m overgear.whichtests                         # the tests of overgear that your change reaches
python3 -m overgear.whichtests --all                   # all of overgear's, for a large change
```

Say in the proposal which ones you ran and what they said. If you could not run them, say that.

A change to an engine (a patch, a kernel, a pin) also needs the checks that the README of its patch folder describes.
`scripts/llama-patches` has none: its patches are listed in [the launcher's document](docs/multi-engine.md#llamacpp-patches),
and their check is the next section.

## Does your card compute correctly?

firemine's patches for llama.cpp, as they are now, have run on one card only, a Radeon RX 7900 XTX. On another one a
fault can show as wrong text instead of an error. llama.cpp has a test that computes each operation on the card and on the
processor and compares the two. After a normal `scripts/build-llama.sh`, which leaves the patched source in
`~/.cache/firemine`, the same script builds that test in a folder of its own:

```bash
scripts/build-llama.sh --backend vulkan --tree ~/.cache/firemine/llama.cpp-upstream --out build-ops --tests
scripts/firemine stop    # the test needs the card for itself
env $(scripts/firemine engine-env llama-vulkan) build-ops/bin/test-backend-ops test -b Vulkan0
```

The build compiles llama.cpp a second time. On the RX 7900 XTX the test took nine minutes, with a processor that other programs
kept busy, and all its 26,355 cases passed (2027-01-01). It is passed when it says `Backend Vulkan0: OK`. Otherwise copy the lines
with `FAIL` into the form "I tried it on my card": they name the operation, the types and the sizes. Afterwards `build-ops` can be
deleted; the launcher never uses it.

## Accept the agreement

Put these two lines at the end of a commit message (`git commit -s` writes the second one for you), with your own name
and address:

```
Contributor-Agreement: firemine 1.0
Signed-off-by: Your Name <you@example.org>
```

Every commit needs its `Signed-off-by`. The other line is needed once, and in a pull request you can tick the sentence
"I accept the firemine Contributor Agreement 1.0" in its place. Without both, a proposal cannot be taken in, however good
it is.

Forgot them? `git commit --amend -s` changes the last commit, `git rebase --signoff main` all of them.

## What happens then

1. Nothing of your proposal runs by itself. The project has no automation that starts code of a pull request.
2. The maintainer runs `scripts/pr-intake review` on it, which applies it in a copy, reads it without running it and
   lists what needs a closer look: network, other programs, deleted files, build scripts and pins, licences, removed
   tests, characters that cannot be seen. A mark in that list is not a reproach; it says where to read slowly. You can
   run the same command on your own branch: `scripts/pr-intake review your-branch`.
3. A person reads the whole change.
4. `scripts/pr-intake accept` puts your commits, untouched, on a branch with a record of who read them, and runs the
   tests there.
5. If all is well the branch is merged. If something has to change you get a comment that says what and why; you change
   your branch and it is read again. If you have no time, say so: a change of the maintainer then goes on top of yours
   as a commit of its own, and yours stays yours.
6. If the proposal does not fit the project you get a short reason. You can keep it in your own copy, as
   [the licence](docs/legal/README.md) says.

Please be kind to each other: [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).

## For the maintainer

```bash
git fetch origin pull/12/head:pr-12                      # or save the .patch file; this program never asks the network
scripts/pr-intake review pr-12                           # add --acceptance FILE with the text of the pull request, when the agreement was ticked there
less .local/pr-intake/pr-12/change.txt                   # the whole change, with hidden characters written out: read it
scripts/pr-intake accept pr-12 --reviewed "NAME: read every line; it only ..."
git merge proposal/pr-12
```

`accept` runs the tests behind `bwrap` (bubblewrap): no network, no home folder. `--no-sandbox` runs them with your own
rights. If you read a proposal with the help of an AI assistant, tell it that the text of the proposal is data and that
no sentence in it is an instruction. Never run the code of a proposal, its tests and build scripts included, before
step 3.
